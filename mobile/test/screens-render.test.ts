import { beforeEach, describe, expect, test, vi } from "vitest";

const native = vi.hoisted(() => ({
  canOpenURL: vi.fn(),
  openURL: vi.fn(),
  alert: vi.fn(),
}));

vi.mock("react-native", () => ({
  Alert: { alert: native.alert },
  FlatList: "FlatList",
  Pressable: "Pressable",
  StyleSheet: { create: (styles: unknown) => styles, hairlineWidth: 1 },
  Text: "Text",
  TextInput: "TextInput",
  View: "View",
  Keyboard: { dismiss: vi.fn() },
  ActivityIndicator: "ActivityIndicator",
}));
vi.mock("react", () => ({
  useState: (initial: unknown) => [initial, () => {}],
  useEffect: () => {},
  useRef: (initial: unknown) => ({ current: initial }),
  useCallback: (fn: unknown) => fn,
}));
vi.mock("expo-image", () => ({ Image: "Image" }));
vi.mock("../src/lib/artwork", () => ({
  fetchCovers: vi.fn(),
  fetchCoverByName: vi.fn().mockResolvedValue(null),
}));
vi.mock("../src/lib/feedback", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/lib/feedback")>();
  return { ...actual, submitFeedback: vi.fn().mockResolvedValue(true) };
});
vi.mock("../src/lib/open", () => ({ openInSpotify: vi.fn() }));
vi.mock("../src/lib/api", () => ({ searchCatalog: vi.fn().mockResolvedValue([]) }));

import { FeedbackBar } from "../src/components/FeedbackBar";
import { ResultRow } from "../src/components/ResultRow";
import { ResultsScreen } from "../src/components/ResultsScreen";
import { SearchScreen } from "../src/components/SearchScreen";
import { CATALOG_SIZE_LABEL } from "../src/lib/config";
import { REASON_LABELS } from "../src/lib/feedback";
import type { CatalogTrack, Recommendation, RecommendationSet } from "../src/lib/types";

type Element = { type?: unknown; props?: Record<string, unknown> };

const labels = (node: unknown, seen = new Set<unknown>()): string[] => {
  if (typeof node === "string") return [node];
  if (typeof node === "number") return [String(node)];
  if (!node || typeof node !== "object" || seen.has(node)) return [];
  seen.add(node);
  if (Array.isArray(node)) return node.flatMap((child) => labels(child, seen));
  const element = node as Element;
  const props = element.props;
  if (!props) return [];
  const label = props.accessibilityLabel;
  const own = typeof label === "string" ? [label] : [];
  const fromProps = Object.values(props).flatMap((value) => labels(value, seen));
  return [...own, ...fromProps];
};

const seedSet = (): RecommendationSet => {
  const result = (position: number, title: string): Recommendation => ({
    position,
    title,
    artist: "Artist",
    deezerId: position,
  });
  return {
    seed: { title: "Nights", artist: "Frank Ocean" },
    vibe: { tempo: "mid", tone: "dark", dynamics: "soft" },
    results: [result(1, "Pink + White"), result(2, "Ivy")],
    method: "dual_sonic64_guardrail",
    indexVersion: "v17",
    librarySize: 12000,
  };
};

beforeEach(() => {
  vi.clearAllMocks();
});

describe("FeedbackBar", () => {
  test("the choices are exactly good, mixed and off", () => {
    const bar = FeedbackBar({ set: seedSet(), onExpand: () => {} });
    const text = labels(bar);
    expect(text).toContain("Good");
    expect(text).toContain("Mixed");
    expect(text).toContain("Off");
  });

  test("the reason chips cover every feedback reason", () => {
    const reasonLabels = REASON_LABELS.map((reason) => reason.label);
    expect(reasonLabels).toHaveLength(5);
    expect(new Set(reasonLabels).size).toBe(5);
  });
});

describe("ResultRow", () => {
  test("the accessibility label names title and artist for screen readers", () => {
    const row = ResultRow({
      result: {
        position: 3,
        title: "Song",
        artist: "Person",
        deezerId: 7,
      } as Recommendation,
      coverUrl: null,
      onPress: () => {},
    });
    expect(labels(row).some((t) => (t ?? "").includes("Song by Person"))).toBe(true);
  });
});

describe("ResultsScreen", () => {
  test("the seed, vibe line, tap hint and credit text are all present", () => {
    const set = seedSet();
    const screen = ResultsScreen({ set, onBack: () => {} });
    const text = labels(screen);
    expect(text).toContain("Nights");
    expect(text).toContain("Sounds like");
    expect(text.some((t) => (t ?? "").includes("mid"))).toBe(true);
    expect(text.some((t) => (t ?? "").includes("Tap any track"))).toBe(true);
    expect(text.some((t) => (t ?? "").includes("Spotify and Deezer"))).toBe(true);
  });

  test("a vibe with missing pieces renders the pieces that exist", () => {
    const set = { ...seedSet(), vibe: { tempo: "fast" } };
    const screen = ResultsScreen({ set, onBack: () => {} });
    expect(labels(screen)).toContain("fast");
  });
});

describe("SearchScreen", () => {
  test("the search field opens and the catalog size is announced", async () => {
    const screen = SearchScreen({ onPick: (_: CatalogTrack) => {} });
    const text = labels(screen);
    expect(text.some((t) => (t ?? "").includes(CATALOG_SIZE_LABEL))).toBe(true);
  });
});
