import AsyncStorage from "@react-native-async-storage/async-storage";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import { fetchRecommendations, searchCatalog } from "../src/lib/api";
import { fetchCover, fetchCoverByName, fetchCovers } from "../src/lib/artwork";
import { FALLBACK_API, PRIMARY_API } from "../src/lib/config";
import { submitFeedback } from "../src/lib/feedback";
import { fetchEmbedMetadata, resolveSharedText } from "../src/lib/resolve";
import type { RecommendationSet } from "../src/lib/types";

const RECOMMENDATIONS = {
  ok: true,
  seed: { title: "Higher", artist: "Creed" },
  results: [{ title: "Jealous", artist: "Nick Jonas" }],
};

const SET: RecommendationSet = {
  seed: { title: "Higher", artist: "Creed" },
  vibe: {},
  results: [{ position: 1, title: "Jealous", artist: "Nick Jonas" }],
  method: "dual_sonic64_guardrail",
  indexVersion: "v1",
  librarySize: 1,
};

function reply(body: unknown, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => String(body),
  };
}

/** Rejects once the request is aborted, like a connection that went quiet. */
function stalled(signal: AbortSignal | undefined): Promise<never> {
  const { promise, reject } = Promise.withResolvers<never>();
  const abort = () => reject(new DOMException("Aborted", "AbortError"));
  if (signal?.aborted) abort();
  signal?.addEventListener("abort", abort);
  return promise;
}

/** Headers arrive, the body never does. */
function stalledBody(signal: AbortSignal | undefined) {
  return { ok: true, status: 200, json: () => stalled(signal), text: () => stalled(signal) };
}

type Handler = (url: string, init: RequestInit) => unknown;

function useFetch(handler: Handler) {
  const mock = vi.fn(async (url: string, init: RequestInit = {}) => handler(url, init));
  vi.stubGlobal("fetch", mock);
  return mock;
}

type Outcome<T> = { value?: T; error?: unknown } | "pending";

/** Lets two minutes pass, so a hang shows up as "pending" instead of a test timeout. */
async function outcome<T>(promise: Promise<T>): Promise<Outcome<T>> {
  const seen: Outcome<T>[] = [];
  promise.then(
    (value) => seen.push({ value }),
    (error: unknown) => seen.push({ error })
  );
  await vi.advanceTimersByTimeAsync(120_000);
  return seen[0] ?? "pending";
}

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("a response body that never arrives", () => {
  test("recommendations move on to the second host", async () => {
    const mock = useFetch((url, init) =>
      url.startsWith(PRIMARY_API) ? stalledBody(init.signal!) : reply(RECOMMENDATIONS)
    );
    const result = await outcome(fetchRecommendations("Higher", "Creed"));
    expect(result).toMatchObject({ value: { results: [{ title: "Jealous" }] } });
    expect(mock.mock.calls[1][0].startsWith(FALLBACK_API)).toBe(true);
  });

  test("search reports that it is offline", async () => {
    useFetch((_url, init) => stalledBody(init.signal!));
    expect(await outcome(searchCatalog("higher"))).toMatchObject({
      error: { name: "ApiError", kind: "offline" },
    });
  });

  test("reading the Spotify page gives up", async () => {
    useFetch((_url, init) => stalledBody(init.signal!));
    expect(await outcome(fetchEmbedMetadata("0VjIjW4GlUZAMYd2vXMi3b"))).toEqual({ value: null });
  });
});

test("a request whose signal is already aborted never waits for the server", async () => {
  useFetch((_url, init) => stalled(init.signal!));
  const controller = new AbortController();
  controller.abort();
  let settled = false;
  searchCatalog("higher", 12, controller.signal).catch(() => (settled = true));
  await vi.advanceTimersByTimeAsync(0);
  expect(settled).toBe(true);
});

describe("a search the server could not answer", () => {
  test("is an error, not an empty result", async () => {
    useFetch(() => reply({ ok: false }, 503));
    expect(await outcome(searchCatalog("higher"))).toMatchObject({
      error: { name: "ApiError", kind: "server" },
    });
  });

  test("does not tell the listener their shared song is missing", async () => {
    const page = `<script id="__NEXT_DATA__" type="application/json">${JSON.stringify({
      props: {
        pageProps: { state: { data: { entity: { name: "Higher", artists: [{ name: "Creed" }] } } } },
      },
    })}</script>`;
    useFetch((url) => (url.includes("/api/search") ? reply({}, 500) : reply(page)));
    expect(
      await outcome(resolveSharedText("https://open.spotify.com/track/0VjIjW4GlUZAMYd2vXMi3b"))
    ).toMatchObject({ error: { name: "ApiError", kind: "server" } });
  });
});

describe("cover art after a failure", () => {
  const cover = { album: { cover_medium: "https://cdn/cover.jpg" } };
  const quota = { error: { type: "Exception", message: "Quota limit exceeded", code: 4 } };

  test("is asked for again once the network is back", async () => {
    useFetch(() => {
      throw new TypeError("Network request failed");
    });
    expect(await fetchCover(9101)).toBeNull();
    useFetch(() => reply(cover));
    expect(await fetchCover(9101)).toBe("https://cdn/cover.jpg");
  });

  test("is asked for again after Deezer's quota error, which is HTTP 200", async () => {
    useFetch(() => reply(quota));
    expect(await fetchCover(9102)).toBeNull();
    expect(await fetchCoverByName("Quota", "Song")).toBeNull();
    useFetch((url) => reply(url.includes("/search") ? { data: [cover] } : cover));
    expect(await fetchCover(9102)).toBe("https://cdn/cover.jpg");
    expect(await fetchCoverByName("Quota", "Song")).toBe("https://cdn/cover.jpg");
  });

  test("is not asked for again when Deezer has no such track", async () => {
    const mock = useFetch(() => reply({ error: { message: "no data", code: 800 } }));
    await fetchCover(9103);
    await fetchCover(9103);
    expect(mock).toHaveBeenCalledTimes(1);
  });

  test("one stalled request does not hold up the rest of the list", async () => {
    useFetch((url, init) => (url.endsWith("/9104") ? stalled(init.signal!) : reply(cover)));
    const covers = new Map<number, string | null>();
    await outcome(fetchCovers([9104, 9105], (id, url) => covers.set(id, url), 1));
    expect(covers.get(9105)).toBe("https://cdn/cover.jpg");
  });
});

describe("submitFeedback", () => {
  test("reports a failure when the install id cannot be stored", async () => {
    useFetch(() => reply({}));
    vi.spyOn(AsyncStorage, "getItem").mockRejectedValue(new Error("disk full"));
    expect(await outcome(submitFeedback(SET, "good", [], ""))).toEqual({ value: false });
  });

  test("reports a failure when the server never answers", async () => {
    useFetch((_url, init) => stalled(init.signal ?? undefined));
    expect(await outcome(submitFeedback(SET, "good", [], ""))).toEqual({ value: false });
  });

  test("still posts the rating as JSON", async () => {
    const mock = useFetch(() => reply({}));
    expect(await outcome(submitFeedback(SET, "off", ["tempo"], ""))).toEqual({ value: true });
    const init = mock.mock.calls[0][1];
    expect(init).toMatchObject({
      method: "POST",
      headers: { "Content-Type": "application/json" },
    });
    expect(JSON.parse(String(init?.body))).toMatchObject({ selection: "off", reasons: ["tempo"] });
  });
});
