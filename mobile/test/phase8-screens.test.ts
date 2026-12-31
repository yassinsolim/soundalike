import { beforeEach, expect, test, vi } from "vitest";

const native = vi.hoisted(() => ({
  canOpenURL: vi.fn(),
  openURL: vi.fn(),
  alert: vi.fn(),
}));

vi.mock("react-native", () => ({
  Alert: { alert: native.alert },
  Linking: { canOpenURL: native.canOpenURL, openURL: native.openURL },
  Pressable: "Pressable",
  ScrollView: "ScrollView",
  StyleSheet: { create: (styles: unknown) => styles },
  Text: "Text",
  View: "View",
}));
vi.mock("expo-image", () => ({ Image: "Image" }));

import { ChooseScreen } from "../src/components/ChooseScreen";
import { openInSpotify } from "../src/lib/open";
import type { CatalogTrack, SharedTrack } from "../src/lib/types";

beforeEach(() => {
  vi.resetAllMocks();
});

test("a phone that cannot open Spotify or the web player says so instead of rejecting", async () => {
  native.canOpenURL.mockResolvedValue(false);
  native.openURL.mockRejectedValue(new Error("No Activity found to handle Intent"));
  await expect(openInSpotify("Nights", "Frank Ocean")).resolves.toBeUndefined();
  expect(native.alert).toHaveBeenCalledTimes(1);
});

test("the web player opens without a message when the app is missing", async () => {
  native.canOpenURL.mockImplementation(async (uri: string) => uri.startsWith("https:"));
  native.openURL.mockResolvedValue(true);
  await openInSpotify("Nights", "Frank Ocean");
  expect(native.openURL).toHaveBeenCalledTimes(1);
  expect(native.openURL.mock.calls[0][0]).toMatch(/^https:/);
  expect(native.alert).not.toHaveBeenCalled();
});

type Node = { type?: unknown; props?: { children?: unknown; accessibilityLabel?: string } };

/** The component names around the element with this label, outermost first. */
function ancestors(node: unknown, label: string): unknown[] | null {
  if (Array.isArray(node)) {
    for (const child of node) {
      const found = ancestors(child, label);
      if (found) return found;
    }
    return null;
  }
  const element = node as Node | null;
  if (!element?.props) return null;
  if (element.props.accessibilityLabel === label) return [];
  const found = ancestors(element.props.children, label);
  return found && [element.type, ...found];
}

test("every possible match can be scrolled to", () => {
  const matches = Array.from({ length: 30 }, (_, row) => ({ row, title: `Song ${row}`, artist: "A" }));
  const screen = ChooseScreen({
    shared: { title: "Song", artist: "A" } as SharedTrack,
    matches: matches as unknown as CatalogTrack[],
    onPick: () => {},
    onCancel: () => {},
  });
  expect(ancestors(screen, "Song 29 by A")).toContain("ScrollView");
});
