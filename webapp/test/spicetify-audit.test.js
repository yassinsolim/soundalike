// Regression tests for the Spotify extension: stalled response bodies, parts of short songs and
// matching a result to the right Spotify track.
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const extensionSource = fs.readFileSync(
  new URL("../../integrations/spicetify/soundalike.js", import.meta.url),
  "utf8",
);

const response = (status, body) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => body,
});

// Headers arrive, the body never does: it only ends when the request is aborted.
const stalledResponse = (init) => ({
  ok: true,
  status: 200,
  json: () => new Promise((_resolve, reject) => {
    init.signal.addEventListener("abort", () => reject(init.signal.reason));
  }),
});

async function waitFor(predicate, message, timeoutMs = 2000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  assert.fail(`Timed out waiting for ${message}`);
}

const track = (title, artist, id) => ({
  __typename: "Track",
  name: title,
  uri: `spotify:track:${id}`,
  albumOfTrack: {
    name: title,
    uri: `spotify:album:${id}`,
    coverArt: { sources: [{ url: "https://i.scdn.co/image/cover", width: 300 }] },
  },
  artists: { items: [{ uri: "spotify:artist:one", profile: { name: artist } }] },
});

const matches = (main) => ({
  ok: true,
  query: {
    id: 9,
    title: "Blinding Lights",
    artist: "The Weeknd",
    language: "en",
    language_mode: "same",
    parts: { min_s: 10, max_s: 30, preview_s: 30, song_offset_s: 0 },
  },
  results: { best: main, main, listeners: [], melody: [], samples: [], sonic: [] },
});

const someMatches = matches([{ id: 31, title: "Save Your Tears", artist: "The Weeknd", basis: "audio" }]);

// The extension in a page just real enough to draw its results: an element exists when the markup holds
// its class. topHits and songHits are what Spotify's first and second search answer.
function loadExtension({ anysong, topHits = [], songHits = [], timerScale = 1 }) {
  let search;
  let page;
  const storage = new Map();
  const requests = [];

  const element = (extra = {}) => ({
    style: {},
    dataset: {},
    children: [],
    className: "",
    innerHTML: "",
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    appendChild(child) {
      child.parentElement = this;
      this.children.push(child);
      if (child.className === "sa-results-host") {
        page = child.children.find((node) => node.className === "sa-results");
      }
    },
    replaceChildren() {},
    remove() {},
    focus() {},
    contains: () => false,
    setAttribute() {},
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 1200, height: 700 }),
    querySelector(selector) {
      return this.querySelectorAll(selector)[0] || null;
    },
    querySelectorAll(selector) {
      const name = selector.match(/^\.([\w-]+)$/)?.[1];
      if (!name) return [];
      if (this.drawn !== this.innerHTML) {
        this.drawn = this.innerHTML;
        this.found = new Map();
      }
      if (!this.found.has(name)) {
        const tags = this.innerHTML.match(new RegExp(`<\\w+ class="${name}"[^>]*>`, "g")) || [];
        this.found.set(name, tags.map((tag) => element({
          dataset: Object.fromEntries(
            [...tag.matchAll(/data-(\w+)="([^"]*)"/g)].map(([, key, value]) => [key, value]),
          ),
        })));
      }
      return this.found.get(name);
    },
    ...extra,
  });

  const main = element();
  const listeners = [];
  const history = {
    location: { pathname: "/" },
    listen(callback) {
      listeners.push(callback);
    },
    push(value) {
      const { pathname, state } = typeof value === "string" ? { pathname: value } : value;
      Object.assign(this.location, { pathname, state });
      listeners.forEach((callback) => callback({ pathname, state }));
    },
  };
  const definitions = Object.fromEntries(
    ["getTrack", "searchModalResults", "searchTracks", "queryArtistRelated"].map((name) => [name, { name }]),
  );
  const answers = {
    getTrack: () => ({
      trackUnion: { name: "Blinding Lights", firstArtist: { items: [{ profile: { name: "The Weeknd" } }] } },
    }),
    searchModalResults: () => ({
      searchV2: { topResultsV2: { itemsV2: topHits.map((data) => ({ item: { data } })) } },
    }),
    searchTracks: () => ({
      searchV2: { tracksV2: { items: songHits.map((data) => ({ item: { data } })) } },
    }),
    queryArtistRelated: () => ({}),
  };
  const context = {
    AbortController,
    URLSearchParams,
    clearTimeout,
    setTimeout: (callback, ms = 0) => setTimeout(callback, ms * timerScale),
    console: { log() {}, warn() {}, error() {} },
    async fetch(url, init) {
      if (!url.startsWith("https://soundalike.yassin.app/api/anysong/")) throw new TypeError("offline");
      requests.push(new URL(url));
      return anysong(new URL(url), init);
    },
    document: {
      body: element(),
      createElement: () => element(),
      createTextNode: (text) => ({ textContent: text }),
      querySelector: (selector) => (selector === "main" ? main : null),
    },
    Spicetify: {
      ContextMenu: {
        Item: class {
          constructor(_label, callback) {
            search = callback;
          }
          register() {}
        },
      },
      GraphQL: {
        Definitions: definitions,
        Request: async (definition) => ({ data: answers[definition.name]() }),
      },
      LocalStorage: {
        get: (key) => storage.get(key) ?? null,
        set: (key, value) => storage.set(key, value),
        remove: (key) => storage.delete(key),
      },
      Platform: { History: history },
      Player: { addEventListener() {} },
      React: { createElement: () => ({}) },
      ReactDOM: { createRoot: () => ({ render() {}, unmount() {} }) },
      ReactJSX: { jsx() {} },
      URI: {},
      showNotification() {},
    },
  };
  context.window = context;
  vm.createContext(context);
  vm.runInContext(extensionSource, context);
  return {
    requests,
    search: () => search(["spotify:track:test"]),
    html: () => page?.innerHTML || "",
    find: (selector) => page?.querySelector(selector),
    findAll: (selector) => page?.querySelectorAll(selector) || [],
    savedTrack(id) {
      for (const [key, value] of storage) {
        if (key.startsWith("soundalike:spicetify-cache")) return JSON.parse(value).spotifyTracks?.[id]?.value;
      }
      return undefined;
    },
  };
}

test("Best matches stop waiting when the response body stalls", async () => {
  const app = loadExtension({
    anysong: async (_url, init) => stalledResponse(init),
    timerScale: 0.002,
  });
  await app.search();
  await waitFor(() => app.requests.length > 0, "the request");
  await waitFor(
    () => app.html().includes("Best matches are unavailable right now."),
    "the error in place of the loading list",
  );
});

test("a part of a song shorter than 30 seconds stays inside the song", async () => {
  const app = loadExtension({
    anysong: async (url) => (url.searchParams.get("info")
      ? response(200, { ok: true, duration: 22, min_s: 10, max_s: 30 })
      : response(200, someMatches)),
  });
  await app.search();
  await waitFor(() => app.find(".sa-part-open")?.onclick, "the Match a part button");
  app.find(".sa-part-open").onclick();
  await waitFor(() => /aria-label="Match a part of the song"/.test(app.html()), "the whole-song picker");

  const lengths = app.findAll(".sa-part-length");
  assert.deepEqual(lengths.map((button) => button.dataset.length), ["10", "15", "20"]);
  lengths.at(-1).onclick();
  app.find(".sa-part-apply").onclick();
  const partRequest = () => app.requests.find((url) =>
    url.pathname.endsWith("/part") && url.searchParams.has("start"));
  await waitFor(partRequest, "the part request");
  const start = Number(partRequest().searchParams.get("start"));
  const end = Number(partRequest().searchParams.get("end"));
  assert.ok(start >= 0 && end <= 22, `${start}-${end} is outside the song`);
  assert.equal(end - start, 20);
});

for (const [wanted, artist, wrong, cacheId] of [
  ["HUMBLE.", "Kendrick Lamar", "u", "result:humble::kendrick lamar"],
  ["Sun", "Some Band", "Sunflower", "result:sun::some band"],
  ["Plus", "Ed Sheeran", "+", "result:plus::ed sheeran"],
]) {
  test(`"${wanted}" is not matched to the same artist's "${wrong}"`, async () => {
    const app = loadExtension({
      anysong: async () => response(200, matches([{ id: 31, title: wanted, artist, basis: "audio" }])),
      topHits: [track(wrong, artist, "wrong")],
      songHits: [track(wrong, artist, "wrong"), track(wanted, artist, "right")],
    });
    await app.search();
    await waitFor(() => app.savedTrack(cacheId), "the Spotify track");
    assert.equal(app.savedTrack(cacheId).uri, "spotify:track:right");
  });
}

test("a version suffix still matches the song", async () => {
  const app = loadExtension({
    anysong: async () => response(200, someMatches),
    topHits: [track("Save Your Tears - Remastered", "The Weeknd", "remaster")],
  });
  await app.search();
  await waitFor(() => app.savedTrack("result:save your tears::the weeknd"), "the Spotify track");
  assert.equal(app.savedTrack("result:save your tears::the weeknd").uri, "spotify:track:remaster");
});
