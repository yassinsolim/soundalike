import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { webcrypto } from "node:crypto";
import fs from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const extensionSource = fs.readFileSync(
  new URL("../../integrations/spicetify/soundalike.js", import.meta.url),
  "utf8",
);

const recommendation = {
  ok: true,
  seed: { title: "Blinding Lights", artist: "The Weeknd" },
  vibe: { low_end: "balanced", dynamics: "moderate", tone: "neutral" },
  method: "dual_sonic64_guardrail",
  ranking_policy: "model-quality-v1",
  results: [],
};

function response(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return body;
    },
  };
}

function deferred() {
  let resolve;
  const promise = new Promise((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

async function waitFor(predicate, timeoutMs = 500) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  assert.fail("Timed out waiting for condition");
}

function loadExtension(fetchImpl, options = {}) {
  let handler;
  let registeredMenuItems = 0;
  let currentPage;
  const notifications = [];
  const history = [];
  const played = [];
  const contextPlays = [];
  const playerState = { context: null, item: null };
  const queuedSongs = [];
  const queueState = [...(options.queued || [])];
  const removedFromQueue = [];
  const nowPlayingMenuItems = [];
  const songChangeListeners = [];
  const playPauseListeners = [];
  const graphqlRequests = [];
  const cosmosRequests = [];
  const isrcRequests = [];
  const metadataRequests = [];
  const logs = [];
  const historyListeners = [];
  const storage = options.storage || new Map();
  const bestRequests = [];
  const tabFocus = [];
  // Indexes 0 and 1 stay Best matches and Sounds like; a page exposes only the
  // tabs its markup draws, in page order.
  const tabs = ["best", "sounds", "listeners", "melody"].map((view) => ({
    dataset: { view },
    onclick: null,
    onkeydown: null,
    focus() {
      tabFocus.push(view);
      context.document.activeElement = this;
    },
  }));
  const offerButton = { onclick: null };
  // The header's play button keeps its icon class and labels like a node.
  const seedPlayButton = (() => {
    const classes = new Set();
    const attributes = new Map();
    return {
      onclick: null,
      classList: {
        toggle(name, force = !classes.has(name)) {
          if (force) classes.add(name);
          else classes.delete(name);
          return force;
        },
        contains(name) {
          return classes.has(name);
        },
      },
      setAttribute(name, value) {
        attributes.set(name, String(value));
      },
      getAttribute(name) {
        return attributes.get(name) ?? null;
      },
    };
  })();
  const languageToggleButton = { onclick: null };
  const audioOnlyButton = {
    onclick: null,
    focus() {
      context.document.activeElement = this;
    },
  };
  const stemsButtons = { back: [], retry: [], play: [] };
  // Show more and the Recent controls keep their state like nodes; a page's
  // own markup sets how they start.
  const moreButton = { onclick: null, hidden: true, disabled: false, textContent: "Show more" };
  const recentToggle = {
    onclick: null,
    attributes: {},
    setAttribute(name, value) {
      this.attributes[name] = String(value);
    },
  };
  const recentPanel = { hidden: true };
  // Match a part's controls, by the last part of their class name, and the
  // length buttons of the page drawn last.
  const partControls = {};
  let partLengths = [];
  const recentClear = { onclick: null };
  // The Recent rows of the page drawn last.
  let recentItems = [];
  const topbarButtons = [];
  const historyEntries = [{ pathname: "/" }];
  function mountHost(parent, value) {
    value.parentElement = parent;
    parent.children.push(value);
    if (value.className !== "sa-results-host") return;
    currentPage = value.children.find((child) => child.className === "sa-results");
    Object.assign(moreButton, { hidden: true, disabled: false, textContent: "Show more" });
    recentPanel.hidden = /class="sa-recent" hidden/.test(currentPage?.innerHTML || "");
  }
  // Best matches are offline unless a test opts in, so the older tests keep
  // exercising the Sounds like flow they were written for.
  async function fetchWithBestMatches(url, init) {
    if (String(url).startsWith("https://soundalike.yassin.app/api/anysong/")) {
      bestRequests.push(String(url));
      return options.bestFetch
        ? options.bestFetch(String(url), init)
        : Promise.reject(new TypeError("Best matches are offline in this test"));
    }
    // The seed's ISRC from Spotify's metadata service: an ISRC (answered as
    // JSON), { text } for a raw reply, { status } for a refusal, or an Error.
    if (String(url).startsWith("https://spclient.wg.spotify.com/metadata/4/track/")) {
      isrcRequests.push(String(url));
      metadataRequests.push({ url: String(url), headers: { ...init?.headers } });
      const answer = await options.isrc?.metadata;
      if (answer instanceof Error) throw answer;
      const status = answer?.status || 200;
      const text = typeof answer?.text === "string"
        ? answer.text
        : JSON.stringify(
          typeof answer === "string" ? { external_id: [{ type: "isrc", id: answer }] } : {});
      return { ok: status >= 200 && status < 300, status, async text() { return text; } };
    }
    return fetchImpl(url, init);
  }
  const scaledSetTimeout = options.timerScale
    ? (callback, ms = 0, ...args) =>
      setTimeout(callback, Math.round(ms * options.timerScale), ...args)
    : setTimeout;
  const rows = (options.results || []).map((_, index) => {
    const classes = new Set();
    return {
      dataset: { index: String(index) },
      hidden: index >= 20,
      style: {},
      classList: {
        toggle(name, force = !classes.has(name)) {
          if (force) classes.add(name);
          else classes.delete(name);
          return force;
        },
        contains(name) {
          return classes.has(name);
        },
      },
      querySelector() {
        return null;
      },
    };
  });
  const languageStatus = { textContent: "" };
  const languageLoading = { hidden: false };
  const listNote = {
    hidden: false,
    textContent: "",
    children: [],
    replaceChildren(...nodes) {
      this.children = nodes;
      this.textContent = nodes
        .map((node) => (typeof node === "string" ? node : node.textContent))
        .join("");
    },
  };
  function control(value = "") {
    const classes = new Set();
    return {
      value,
      checked: false,
      disabled: false,
      hidden: false,
      textContent: "",
      classList: {
        add(name) {
          classes.add(name);
        },
        remove(name) {
          classes.delete(name);
        },
        contains(name) {
          return classes.has(name);
        },
      },
    };
  }
  const feedback = {
    panel: { ...control(), hidden: true, dataset: {} },
    details: { ...control(), hidden: true },
    ratings: ["good", "mixed", "off"].map(control),
    reasons: [
      "style",
      "mood_energy",
      "tempo",
      "vocals_language",
      "instruments_timbre",
    ].map(control),
    note: { ...control(), maxLength: 280 },
    count: control(),
    question: control(),
    actions: control(),
    preference: { ...control(), hidden: true },
    keepShowing: control(),
    stopShowing: control(),
    send: { ...control(), disabled: true },
    dismiss: control(),
    status: control(),
  };
  function queryPage(selector) {
    if (selector === ".sa-language-status") return languageStatus;
    if (selector === ".sa-language-loading") return languageLoading;
    if (selector === ".sa-list-note") return listNote;
    if (selector === ".sa-language-toggle") return languageToggleButton;
    const controls = {
      ".sa-feedback": feedback.panel,
      ".sa-feedback-details": feedback.details,
      ".sa-feedback-note": feedback.note,
      ".sa-feedback-count": feedback.count,
      ".sa-feedback-question": feedback.question,
      ".sa-feedback-actions": feedback.actions,
      ".sa-feedback-preference": feedback.preference,
      ".sa-feedback-keep-showing": feedback.keepShowing,
      ".sa-feedback-stop-showing": feedback.stopShowing,
      ".sa-feedback-send": feedback.send,
      ".sa-feedback-dismiss": feedback.dismiss,
      ".sa-feedback-status": feedback.status,
    };
    if (controls[selector]) return controls[selector];
    const tab = selector.match(/^\.sa-tab\[data-view="(\w+)"\]$/);
    if (tab) return tabs.find((item) => item.dataset.view === tab[1]) || null;
    const match = selector.match(/data-index="(\d+)"/);
    return match ? rows[Number(match[1])] : null;
  }
  function queryAllPage(selector) {
    if (selector === ".sa-row") return rows;
    if (selector === 'input[name="sa-feedback-rating"]') {
      return feedback.ratings;
    }
    if (selector === 'input[name="sa-feedback-reason"]') {
      return feedback.reasons;
    }
    return [];
  }
  function makeDiv() {
    return {
      className: "",
      innerHTML: "",
      style: {},
      children: [],
      parentElement: null,
      appendChild(value) {
        value.parentElement = this;
        this.children.push(value);
      },
      remove() {
        if (this.parentElement?.children) {
          this.parentElement.children = this.parentElement.children.filter(
            (child) => child !== this,
          );
        }
        if (this.className === "sa-results-host") currentPage = undefined;
      },
      querySelector(selector) {
        // Stems draws its own Back and Try again buttons into its panel.
        const stemsButton = selector.match(/^\.sa-dx-(back|retry)$/);
        if (stemsButton) {
          if (!this.innerHTML.includes(`class="sa-dx-${stemsButton[1]}"`)) return null;
          const button = {
            onclick: null,
            focus() {
              context.document.activeElement = this;
            },
          };
          stemsButtons[stemsButton[1]].push(button);
          return button;
        }
        if (selector === ".sa-best-offer") {
          return this.innerHTML.includes('class="sa-best-offer"')
            ? offerButton
            : null;
        }
        if (selector === ".sa-seed-play") {
          return this.innerHTML.includes('class="sa-seed-play"')
            ? seedPlayButton
            : null;
        }
        if (selector === ".sa-language-toggle") {
          return this.innerHTML.includes('class="sa-language-toggle"')
            ? languageToggleButton
            : null;
        }
        if (selector === ".sa-more") {
          return this.innerHTML.includes('class="sa-more"') ? moreButton : null;
        }
        if (selector === ".sa-recent-toggle") {
          return this.innerHTML.includes('class="sa-recent-toggle"') ? recentToggle : null;
        }
        if (selector === ".sa-recent") {
          return this.innerHTML.includes('class="sa-recent"') ? recentPanel : null;
        }
        if (selector === ".sa-recent-clear") {
          return this.innerHTML.includes('class="sa-recent-clear"') ? recentClear : null;
        }
        if (selector === ".sa-audio-only") {
          return this.innerHTML.includes('class="sa-audio-only"')
            ? audioOnlyButton
            : null;
        }
        // Match a part's controls keep handlers, styles and attributes like nodes.
        const partControl = selector.match(/^\.sa-part-(open|clear|track|span|label|play|apply|cancel)$/);
        if (partControl) {
          const name = partControl[1];
          if (!this.innerHTML.includes(`class="sa-part-${name}"`)) return null;
          const node = (partControls[name] ||= {
            onclick: null,
            onkeydown: null,
            style: {},
            attributes: {},
            textContent: "",
            disabled: false,
            setAttribute(key, value) {
              this.attributes[key] = String(value);
            },
            focus() {
              context.document.activeElement = this;
            },
            getBoundingClientRect() {
              return { left: 0, top: 0, width: 300, height: 48 };
            },
            setPointerCapture() {},
          });
          if (name === "apply") {
            node.disabled = this.innerHTML.includes('class="sa-part-apply" type="button" disabled');
          }
          return node;
        }
        return queryPage(selector);
      },
      querySelectorAll(selector) {
        if (selector === ".sa-tab") {
          const at = (tab) => this.innerHTML.indexOf(`data-view="${tab.dataset.view}"`);
          return tabs.filter((tab) => at(tab) >= 0).sort((left, right) => at(left) - at(right));
        }
        if (selector === ".sa-recent-item") {
          recentItems = [...this.innerHTML.matchAll(
            /<button class="sa-recent-item" type="button" data-uri="([^"]*)"/g,
          )].map(([, uri]) => ({ onclick: null, dataset: { uri } }));
          return recentItems;
        }
        if (selector === ".sa-part-length") {
          // One set per drawn page: redrawing in place asks for them again.
          if (this.partLengths) return this.partLengths;
          partLengths = this.partLengths = [...this.innerHTML.matchAll(
            /<button class="sa-part-length" type="button" data-length="(\d+)"/g,
          )].map(([, length]) => ({
            onclick: null,
            dataset: { length },
            attributes: {},
            setAttribute(key, value) {
              this.attributes[key] = String(value);
            },
          }));
          return partLengths;
        }
        if (selector === ".sa-part-mode") {
          // One set per drawn page, like the lengths: the page binds handlers to them when it is drawn.
          return (this.partModes ||= [...this.innerHTML.matchAll(
            /<button class="sa-part-mode" type="button" data-mode="(\w+)"/g,
          )].map(([, mode]) => ({ onclick: null, dataset: { mode } })));
        }
        if (selector === ".sa-dx-play") {
          const buttons = [...this.innerHTML.matchAll(
            /<button class="sa-dx-play" type="button" data-uri="([^"]*)" data-title="([^"]*)"/g,
          )].map(([, uri, title]) => ({ onclick: null, dataset: { uri, title } }));
          stemsButtons.play.push(...buttons);
          return buttons;
        }
        return queryAllPage(selector);
      },
      contains(node) {
        return this.className === "sa-results-host" &&
          (tabs.includes(node) || node === offerButton || node === audioOnlyButton ||
            Object.values(partControls).includes(node));
      },
    };
  }
  const nativeChild = { id: "spotify-owned-content" };
  let pageContainer;
  const body = {
    children: [],
    appendChild(value) {
      mountHost(this, value);
    },
  };
  // Spotify's main view panel (mainViewPanel), where current clients put the
  // page; collapsedMain: a <main> a theme left without a box.
  const mainViewPanel = options.mainViewPanel ? {
    children: [],
    parentElement: null,
    matches(selector) {
      return selector.split(",").some((part) => part.trim() === ".Root__main-view");
    },
    appendChild(value) {
      mountHost(this, value);
    },
    getBoundingClientRect() {
      return { left: 300, top: 64, width: 900, height: 700 };
    },
  } : null;
  const collapsedMain = {
    getBoundingClientRect() {
      return { left: 72, top: 64, width: 1200, height: 0 };
    },
  };
  const wrap = makeDiv();
  const registry = {};
  const platform = {};
  const AppProvider = function AppProvider() {};
  const PlatformContextProvider = function PlatformContextProvider() {};
  const RegistryProvider = function RegistryProvider() {};
  const StoreProvider = function StoreProvider() {};
  const storeValue = {
    store: { getState() {} },
    subscription: {},
  };
  const nativeHost = {
    "__reactFiber$test": {
      tag: 10,
      memoizedProps: {
        value: { isDesktop: true, isWeb: false, ui: {} },
      },
      elementType: AppProvider,
      return: {
        tag: 10,
        memoizedProps: { value: platform },
        elementType: PlatformContextProvider,
        return: {
          tag: 10,
          memoizedProps: { value: registry },
          elementType: RegistryProvider,
          return: {
            tag: 10,
            memoizedProps: { value: storeValue },
            elementType: StoreProvider,
            return: null,
          },
        },
      },
    },
  };
  pageContainer = {
    parentElement: null,
    children: [nativeChild],
    getBoundingClientRect() {
      return { left: 72, top: 64, width: 1200, height: 720 };
    },
    replaceChildren() {
      throw new Error("Soundalike must not replace Spotify-owned children");
    },
    ...(options.nativeMenus ? nativeHost : {}),
  };
  const RightClickMenu = function RightClickMenu() {};
  const TrackMenu = function TrackMenu() {};
  const PlatformProvider = function PlatformProvider() {};
  const React = {
    Suspense: Symbol("Suspense"),
    ...(options.reactComponent ? {
      Component: class {
        constructor(props) {
          this.props = props;
        }
      },
    } : {}),
    createElement(type, props, ...children) {
      return {
        type,
        props: {
          ...(props || {}),
          children: children.length <= 1 ? children[0] : children,
        },
      };
    },
  };
  const context = {
    AbortController,
    Date,
    URLSearchParams,
    atob,
    clearTimeout,
    crypto: webcrypto,
    fetch: fetchWithBestMatches,
    setTimeout: scaledSetTimeout,
    console: {
      error() {},
      log(...values) {
        logs.push(values.join(" "));
      },
      warn() {},
    },
    document: {
      activeElement: null,
      body,
      createElement(tag) {
        if (tag !== "div") return {};
        if (!wrap.className && !wrap.innerHTML) return wrap;
        return makeDiv();
      },
      createTextNode(text) {
        return { textContent: String(text) };
      },
      querySelector(selector) {
        if (selector === ".Root__main-view") return mainViewPanel;
        if (options.collapsedMain) {
          if (selector === "main") return collapsedMain;
          return selector === ".main-view-container" ? pageContainer : null;
        }
        if (
          selector === "main" ||
          selector === '[data-testid="main-view-container"]'
        ) {
          return pageContainer;
        }
        return options.nativeMenus && selector === '[data-testid="now-playing-bar"]'
          ? nativeHost
          : null;
      },
    },
  };
  class GraphQLDefinition {
    constructor(name, operation, sha256Hash, value) {
      this.name = name;
      this.operation = operation;
      this.sha256Hash = sha256Hash;
      this.value = value;
    }
  }
  const getTrack = new GraphQLDefinition("getTrack", "query", "get-track", null);
  const searchModalResults = new GraphQLDefinition(
    "searchModalResults",
    "query",
    "search-modal",
    null,
  );
  const searchTracks = new GraphQLDefinition(
    "searchTracks",
    "query",
    "search-tracks",
    null,
  );
  const queryArtistRelated = new GraphQLDefinition(
    "queryArtistRelated",
    "query",
    "artist-related",
    null,
  );
  const definitions = { getTrack, searchModalResults };
  if (options.includeSearchTracksDefinition !== false) {
    definitions.searchTracks = searchTracks;
  }
  if (options.includeRelatedArtistsDefinition !== false) {
    definitions.queryArtistRelated = queryArtistRelated;
  }
  const languageAttempts = new Map();
  const player = {
    data: options.playingTrackUri ? { item: { uri: options.playingTrackUri } } : null,
    addEventListener(type, callback) {
      if (type === "songchange") songChangeListeners.push(callback);
      if (type === "onplaypause") playPauseListeners.push(callback);
    },
    async playUri(uri) {
      played.push(uri);
    },
  };
  context.Spicetify = {
    ContextMenu: {
      Item: class {
        constructor(_label, callback) {
          handler = callback;
        }
        register() {
          registeredMenuItems += 1;
        }
      },
    },
    // Spicetify 2.46's low-level menu items, which see each menu's raw props.
    ...(options.contextMenuV2 ? {
      ContextMenuV2: {
        Item: class {
          constructor(config) {
            this.config = config;
          }
          register() {
            nowPlayingMenuItems.push(this.config);
          }
        },
        parseProps(props) {
          if (!props) return undefined;
          const uri = props.uri ?? props.item?.uri ?? props.reference?.uri;
          const uris = props.uris ?? (uri ? [uri] : undefined);
          return uris ? [uris, undefined, props.contextUri ?? props.context?.uri] : undefined;
        },
      },
    } : {}),
    ...(options.spicetifyVersion === undefined
      ? {}
      : { Config: { version: options.spicetifyVersion } }),
    GraphQL: {
      Definitions: definitions,
      async Request(definition, variables) {
        graphqlRequests.push({ definition, variables });
        await options.beforeGraphqlRequest?.(definition, variables);
        if (definition === getTrack) {
          if (options.seedTrack && variables?.uri === "spotify:track:test") {
            return {
              data: { trackUnion: options.seedTrack },
            };
          }
          if (
            options.spotifyTrackDetails &&
            variables?.uri === options.spotifyTrackDetails.uri
          ) {
            return {
              data: { trackUnion: options.spotifyTrackDetails },
            };
          }
          return {
            data: {
              trackUnion: {
                name: "Blinding Lights",
                firstArtist: { items: [{ profile: { name: "The Weeknd" } }] },
              },
            },
          };
        }
        if (definition === queryArtistRelated) {
          return {
            data: {
              artistUnion: {
                relatedContent: {
                  relatedArtists: {
                    items: options.relatedArtists || [],
                  },
                },
              },
            },
          };
        }
        if (definition === searchTracks || definition?.name === "searchTracks") {
          const tracks = options.spotifyTrackSearchResults?.[variables.searchTerm] || [];
          return {
            data: {
              searchV2: {
                tracksV2: {
                  items: tracks.map((track) => ({
                    item: { data: track },
                  })),
                },
              },
            },
          };
        }
        assert.equal(definition, searchModalResults);
        return {
          data: {
            searchV2: {
              topResultsV2: {
                itemsV2: (
                  options.spotifyTracks?.[variables.searchTerm] ||
                  options.spotifyTrack
                )
                  ? [{
                    item: {
                      data: options.spotifyTracks?.[variables.searchTerm] ||
                        options.spotifyTrack,
                    },
                  }]
                  : [],
              },
            },
          },
        };
      },
    },
    ...((options.languageByTrackId || options.isrc) ? {
      CosmosAsync: {
        async get(url) {
          // The seed's ISRC from the Web API; the metadata service is fetched.
          if (url.includes("api.spotify.com/v1/tracks/")) {
            isrcRequests.push(url);
            const answer = await options.isrc?.webApi;
            if (answer instanceof Error) throw answer;
            return answer ? { external_ids: { isrc: answer } } : {};
          }
          cosmosRequests.push(url);
          const trackId = url.match(/\/track\/([^?]+)/)?.[1];
          const configured = options.languageByTrackId?.[trackId];
          const attempt = languageAttempts.get(trackId) || 0;
          languageAttempts.set(trackId, attempt + 1);
          const language = Array.isArray(configured)
            ? configured[Math.min(attempt, configured.length - 1)]
            : configured;
          if (language?.error) throw new Error(language.error);
          return language
            ? { lyrics: { language } }
            : { code: 404, error: "lyrics unavailable" };
        },
      },
    } : {}),
    Platform: {
      // spotifyToken: null leaves the client without an access token.
      ...(options.spotifyToken !== null ? {
        AuthorizationAPI: {
          async getState() {
            if (options.authorizationFails) throw new Error("no state");
            return { token: { accessToken: options.spotifyToken || "spotify-token" } };
          },
        },
      } : {}),
      ...(options.sessionToken ? { Session: { accessToken: options.sessionToken } } : {}),
      History: {
        location: { pathname: "/" },
        listen(callback) {
          historyListeners.push(callback);
        },
        push(value) {
          const path = typeof value === "string" ? value : value.pathname;
          const state = typeof value === "string" ? undefined : value.state;
          history.push(path);
          historyEntries.push({ pathname: path, search: value?.search || "", state });
          this.location.pathname = path;
          this.location.state = state;
          if (path !== "/soundalike") currentPage = undefined;
          for (const listener of historyListeners) {
            listener({ pathname: path, state });
          }
        },
      },
      Registry: registry,
      ...(options.spotifyVersion === undefined
        ? {}
        : { version: options.spotifyVersion }),
      ...(options.playerApi ? {
        PlayerAPI: {
          async play(playContext, origin, playOptions) {
            contextPlays.push({ context: playContext, origin, options: playOptions });
            if (options.playerApi === "fails") {
              throw new Error("Command failed with reasons 'not_playing_context'");
            }
            playerState.context = { uri: playContext.uri };
            playerState.item = { uri: playOptions?.skipTo?.uri };
          },
          getState() {
            return playerState;
          },
          getQueue() {
            return { queued: queueState };
          },
          async addToQueue(items) {
            queuedSongs.push(items);
            // Spotify shows queued songs a moment later, and can drop songs
            // queued just as a song starts.
            await new Promise((resolve) => setTimeout(resolve, 5));
            if (options.dropFirstQueueAdd && queuedSongs.length === 1) return;
            queueState.push(...items);
          },
          async removeFromQueue(items) {
            removedFromQueue.push(items);
            if (options.removeFromQueueFails) throw new Error("Command failed");
            for (const item of items) {
              const at = queueState.findIndex((queued) =>
                queued.uri === item.uri && (!item.uid || queued.uid === item.uid));
              if (at >= 0) queueState.splice(at, 1);
            }
          },
        },
      } : {}),
    },
    Player: player,
    LocalStorage: {
      get(key) {
        return storage.get(key) ?? null;
      },
      set(key, value) {
        storage.set(key, value);
      },
      remove(key) {
        storage.delete(key);
      },
    },
    React,
    ...(options.topbar === false ? {} : {
      Topbar: {
        Button: class {
          constructor(label, icon, onClick) {
            topbarButtons.push({ label, icon, onClick });
          }
        },
      },
    }),
    ReactComponent: { PlatformProvider, RightClickMenu, TrackMenu },
    ReactDOM: {
      createRoot(row) {
        return {
          render(tree) {
            row.tree = tree;
          },
          unmount() {
            delete row.tree;
          },
        };
      },
    },
    ReactJSX: { jsx() {} },
    URI: {},
    _platform: platform,
    showNotification(...args) {
      notifications.push(args);
    },
  };
  context.window = context;
  // spicetifyLate: Spicetify is still starting when the runtime loads, until
  // spicetifyReady() (a readiness API arrives last).
  const readyJsx = context.Spicetify.ReactJSX;
  if (options.spicetifyLate) delete context.Spicetify.ReactJSX;
  vm.createContext(context);
  vm.runInContext(extensionSource, context);
  return {
    spicetifyReady() {
      context.Spicetify.ReactJSX = readyJsx;
    },
    // Another script in the same page, such as a runtime Marketplace injects.
    runScript(source) {
      vm.runInContext(source, context);
    },
    get runtimeVersion() {
      return context.__soundalikeRuntimeVersion;
    },
    components: {
      AppProvider,
      PlatformProvider,
      PlatformContextProvider,
      RegistryProvider,
      RightClickMenu,
      StoreProvider,
      TrackMenu,
    },
    history,
    notifications,
    played,
    contextPlays,
    playerState,
    queuedSongs,
    queueState,
    removedFromQueue,
    storage,
    nowPlayingMenuItems,
    player,
    songChangeListeners,
    playPauseListeners,
    graphqlRequests,
    cosmosRequests,
    logs,
    nativeChildren: pageContainer.children,
    languageStatus,
    languageLoading,
    listNote,
    feedback,
    rows,
    bestRequests,
    isrcRequests,
    metadataRequests,
    tabs,
    tab(view) {
      return tabs.find((item) => item.dataset.view === view);
    },
    tabFocus,
    offerButton,
    seedPlayButton,
    audioOnlyButton,
    stemsButtons,
    moreButton,
    recentToggle,
    recentPanel,
    recentClear,
    partControls,
    get partLengths() {
      return partLengths;
    },
    get recentItems() {
      return recentItems;
    },
    topbarButtons,
    historyEntries,
    mainViewPanel,
    // Spotify's Back button: the entry before the current one.
    back() {
      historyEntries.pop();
      const entry = historyEntries.at(-1);
      const location = context.Spicetify.Platform.History.location;
      location.pathname = entry.pathname;
      location.state = entry.state;
      if (entry.pathname !== "/soundalike") currentPage = undefined;
      for (const listener of historyListeners) listener({ ...entry });
    },
    get resultsHost() {
      return [...body.children, ...(mainViewPanel?.children || [])]
        .find((child) => child.className === "sa-results-host");
    },
    get stemsPanel() {
      return this.resultsHost?.children.find((child) => child.className === "sa-results sa-dx");
    },
    get activeElement() {
      return context.document.activeElement;
    },
    get registeredMenuItems() {
      return registeredMenuItems;
    },
    historyListeners,
    focusOn(node) {
      context.document.activeElement = node;
    },
    get currentPage() {
      return currentPage;
    },
    navigate(path) {
      context.Spicetify.Platform.History.push(path);
    },
    async run(uri = "spotify:track:test") {
      await handler([uri]);
      await new Promise((resolve) => setTimeout(resolve, 0));
      return currentPage;
    },
  };
}

function findElement(node, predicate) {
  if (!node || typeof node !== "object") return null;
  if (predicate(node)) return node;
  const children = node.props?.children;
  for (const child of Array.isArray(children) ? children : [children]) {
    const match = findElement(child, predicate);
    if (match) return match;
  }
  return null;
}

test("starts the optional local probe before the first search", async () => {
  const probe = deferred();
  const urls = [];
  loadExtension((url) => {
    urls.push(url);
    return probe.promise;
  });

  assert.deepEqual(urls, ["http://127.0.0.1:8787/health"]);

  probe.resolve(response(200, { ok: false }));
  await new Promise((resolve) => setTimeout(resolve, 0));
});

test("uses the always-on hosted library when the local companion is unavailable", async () => {
  const urls = [];
  const app = loadExtension(async (url) => {
    urls.push(url);
    if (url === "http://127.0.0.1:8787/health") {
      throw new TypeError("connection refused");
    }
    assert.match(
      url,
      /^https:\/\/soundalike-api\.yassin\.app\/api\/spicetify_recommend\?/,
    );
    return response(200, recommendation);
  });

  const page = await app.run();

  assert.equal(urls[0], "http://127.0.0.1:8787/health");
  assert.equal(urls.length, 2);
  assert.match(
    urls[1],
    /^https:\/\/soundalike-api\.yassin\.app\/api\/spicetify_recommend\?/,
  );
  assert.match(page.innerHTML, /Dual-Sonic64/);
  assert.match(page.innerHTML, /V5 strict \+ artist context/);
  assert.equal(new URL(urls[1]).searchParams.get("v"), "4");
  assert.equal(
    new URL(urls[1]).searchParams.get("language_policy"),
    "spotify-lyrics-strict-v2",
  );
  assert.equal(
    new URL(urls[1]).searchParams.get("ranking_policy"),
    "model-quality-v1",
  );
  assert.equal(new URL(urls[1]).searchParams.get("n"), "20");
  assert.match(page.innerHTML, /HOSTED LIBRARY/);
  assert.deepEqual(app.history, ["/soundalike"]);
  assert.equal(
    app.notifications.some(([message]) => message.includes("first request after idle")),
    false,
  );
});

test("prefers a healthy local companion over the hosted library", async () => {
  const urls = [];
  const app = loadExtension(async (url) => {
    urls.push(url);
    if (url.endsWith("/health")) {
      return response(200, { ok: true });
    }
    assert.equal(url, "http://127.0.0.1:8787/api/recommend");
    return response(200, recommendation);
  });

  const page = await app.run();

  assert.deepEqual(urls, [
    "http://127.0.0.1:8787/health",
    "http://127.0.0.1:8787/api/recommend",
  ]);
  assert.deepEqual(app.bestRequests, []);
  assert.match(page.innerHTML, /LOCAL ENGINE/);
  assert.equal(
    app.notifications.some(([message]) => message.includes("first request after idle")),
    false,
  );
});

test("uses the web app when the primary lacks the strict contract", async () => {
  const urls = [];
  const app = loadExtension(async (url) => {
    urls.push(url);
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    if (url.startsWith("https://soundalike-api.yassin.app")) {
      return response(400, { ok: false, error: "unsupported API version" });
    }
    return response(200, recommendation);
  });

  const page = await app.run();

  assert.equal(urls.length, 3);
  assert.match(
    urls[2],
    /^https:\/\/soundalike\.yassin\.app\/api\/spicetify_recommend\?/,
  );
  assert.equal(new URL(urls[2]).searchParams.get("v"), "4");
  assert.equal(
    new URL(urls[2]).searchParams.get("language_policy"),
    "spotify-lyrics-strict-v2",
  );
  assert.match(page.innerHTML, /HOSTED LIBRARY/);
});

test("uses the web app when the primary returns an outdated ranking policy", async () => {
  const urls = [];
  const app = loadExtension(async (url) => {
    urls.push(url);
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    if (url.startsWith("https://soundalike-api.yassin.app")) {
      return response(200, {
        ...recommendation,
        ranking_policy: "legacy-v1",
      });
    }
    return response(200, recommendation);
  });

  const page = await app.run();

  assert.equal(urls.length, 3);
  assert.match(
    urls[2],
    /^https:\/\/soundalike\.yassin\.app\/api\/spicetify_recommend\?/,
  );
  assert.match(page.innerHTML, /HOSTED LIBRARY/);
});

test("uses the web app when the primary service fails", async () => {
  const urls = [];
  const app = loadExtension(async (url) => {
    urls.push(url);
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    if (url.startsWith("https://soundalike-api.yassin.app")) {
      return response(503, {
        ok: false,
        error: "service unavailable",
      });
    }
    return response(200, recommendation);
  });

  const page = await app.run();

  assert.equal(urls.length, 3);
  assert.match(
    urls[2],
    /^https:\/\/soundalike\.yassin\.app\/api\/spicetify_recommend\?/,
  );
  assert.equal(new URL(urls[2]).searchParams.get("v"), "4");
  assert.match(page.innerHTML, /HOSTED LIBRARY/);
});

test("falls back to hosted results when a healthy local companion later fails", async () => {
  const urls = [];
  const app = loadExtension(async (url) => {
    urls.push(url);
    if (url.endsWith("/health")) {
      return response(200, { ok: true });
    }
    if (url.startsWith("http://127.0.0.1")) {
      return response(500, { ok: false, error: "local engine failed" });
    }
    return response(200, recommendation);
  });

  const page = await app.run();

  assert.deepEqual(urls.slice(0, 2), [
    "http://127.0.0.1:8787/health",
    "http://127.0.0.1:8787/api/recommend",
  ]);
  assert.equal(urls.length, 3);
  assert.match(
    urls[2],
    /^https:\/\/soundalike-api\.yassin\.app\/api\/spicetify_recommend\?/,
  );
  assert.match(page.innerHTML, /HOSTED LIBRARY/);
});

test("uses the legacy hosted POST during a deployment race", async () => {
  const urls = [];
  const app = loadExtension(async (url, options) => {
    urls.push(url);
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    if (url.includes("/api/spicetify_recommend")) {
      return response(404, { error: "not found" });
    }
    assert.equal(url, "https://soundalike.yassin.app/api/recommend");
    assert.equal(options.method, "POST");
    return response(200, recommendation);
  });

  const page = await app.run();
  await app.run();

  assert.equal(urls.length, 7);
  assert.match(page.innerHTML, /HOSTED LIBRARY/);
});

test("shows the hosted library miss without opening an empty page", async () => {
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) {
      throw new TypeError("connection refused");
    }
    return response(422, {
      ok: false,
      error: "This track is not in the hosted library.",
    });
  });

  const page = await app.run();

  assert.equal(page, undefined);
  assert.equal(
    app.notifications.some(([message, isError]) =>
      message.includes("not in the hosted library") && isError === true),
    true,
  );
});

test("renders playlist metadata, plays on double-click, and exposes the native menu", async () => {
  const result = { title: "Take My Breath", artist: "The Weeknd", bpm: 121.7 };
  const spotifyTrack = {
    __typename: "Track",
    name: result.title,
    uri: "spotify:track:verified",
    albumOfTrack: {
      name: "Dawn FM",
      coverArt: { sources: [] },
    },
    artists: {
      items: [{
        profile: { name: result.artist },
      }],
    },
  };
  const spotifyTrackDetails = {
    __typename: "Track",
    name: result.title,
    uri: spotifyTrack.uri,
    albumOfTrack: {
      name: "Dawn FM",
      uri: "spotify:album:verified",
      coverArt: { sources: [] },
    },
    firstArtist: {
      items: [{
        uri: "spotify:artist:verified",
        profile: { name: result.artist },
      }],
    },
    otherArtists: { items: [] },
  };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, {
      ...recommendation,
      results: [result],
    });
  }, {
    nativeMenus: true,
    results: [result],
    spotifyTrack,
    spotifyTrackDetails,
  });

  await app.run();

  const rowTree = app.rows[0].tree;
  const rightClickMenu = findElement(
    rowTree,
    (node) => node.type === app.components.RightClickMenu,
  );
  assert.ok(rightClickMenu);
  assert.ok(findElement(
    rowTree,
    (node) => node.type === app.components.StoreProvider,
  ));
  const trackMenu = findElement(
    rightClickMenu.props.menu,
    (node) => node.type === app.components.TrackMenu,
  );
  assert.equal(
    rightClickMenu.props.menu.props.uri,
    spotifyTrack.uri,
    "registered context actions need the result track URI",
  );
  assert.equal(trackMenu.props.uri, spotifyTrack.uri);
  assert.equal(trackMenu.props.albumUri, spotifyTrackDetails.albumOfTrack.uri);
  assert.deepEqual(JSON.parse(JSON.stringify(trackMenu.props.artists)), [{
    type: "artist",
    name: result.artist,
    uri: "spotify:artist:verified",
  }]);

  const playButton = findElement(
    rowTree,
    (node) => node.props?.className === "sa-play",
  );
  const leadingCell = findElement(
    rowTree,
    (node) => node.props?.className === "sa-leading",
  );
  assert.equal(findElement(leadingCell, (node) => node === playButton), playButton);
  const albumCell = findElement(rowTree, (node) => node.props?.className === "sa-album");
  const albumLink = findElement(albumCell, (node) => node.props?.className === "sa-album-link");
  assert.ok(albumLink, "album name should be a link when the album URI is available");
  assert.equal(albumLink.props.children, "Dawn FM");
  {
    let defaultPrevented = false;
    let propagationStopped = false;
    albumLink.props.onClick({
      preventDefault: () => { defaultPrevented = true; },
      stopPropagation: () => { propagationStopped = true; },
    });
    assert.ok(defaultPrevented, "album link click should prevent default");
    assert.ok(propagationStopped, "album link click should stop propagation");
    assert.equal(app.history.at(-1), "/album/verified", "album link should navigate to the album page");
    app.navigate("/soundalike");
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  assert.equal(
    findElement(rowTree, (node) => node.props?.className === "sa-bpm").props.children,
    "122",
  );
  const rowContent = findElement(
    rowTree,
    (node) => node.props?.className === "sa-row-content",
  );
  assert.equal(rowContent.props.onClick, undefined);
  await rowContent.props.onDoubleClick();
  assert.deepEqual(app.played, [spotifyTrack.uri]);

  let propagationStopped = false;
  await playButton.props.onClick({
    stopPropagation() {
      propagationStopped = true;
    },
  });
  assert.equal(propagationStopped, true);
  assert.deepEqual(app.played, [spotifyTrack.uri, spotifyTrack.uri]);
  assert.deepEqual(app.history, ["/soundalike", "/album/verified", "/soundalike"]);
  assert.ok(app.currentPage);
});

test("keeps Spotify search as the fallback for unresolved result rows", async () => {
  const result = { title: "Catalog Miss", artist: "Unknown Artist" };
  const wrongTrack = {
    __typename: "Track",
    name: result.title,
    uri: "spotify:track:wrong",
    albumOfTrack: { coverArt: { sources: [] } },
    artists: { items: [{ profile: { name: "Unknown Artist Tribute" } }] },
  };
  const splitNameTrack = {
    ...wrongTrack,
    uri: "spotify:track:split-name",
    artists: {
      items: [
        { profile: { name: "Unknown" } },
        { profile: { name: "Artist" } },
      ],
    },
  };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, {
      ...recommendation,
      results: [result],
    });
  }, {
    nativeMenus: true,
    results: [result],
    spotifyTracks: {
      [`${result.title} ${result.artist}`]: wrongTrack,
    },
    spotifyTrackSearchResults: {
      [`${result.title} ${result.artist}`]: [wrongTrack, splitNameTrack],
    },
  });

  await app.run();

  const rowTree = app.rows[0].tree;
  assert.notEqual(rowTree.type, app.components.RightClickMenu);
  const trigger = findElement(
    rowTree,
    (node) => node.props?.className === "sa-row-content",
  );
  assert.equal(trigger.props.onClick, undefined);
  await trigger.props.onDoubleClick();
  assert.deepEqual(app.played, []);
  assert.deepEqual(app.history, [
    "/soundalike",
    "/search/Catalog%20Miss%20Unknown%20Artist",
  ]);
});

test("falls back to Spotify's song-only search when top results omit a track", async () => {
  const result = { title: "Echo (feat. Richard Caddock)", artist: "WRLD" };
  const spotifyTrack = {
    __typename: "Track",
    name: "Echo",
    uri: "spotify:track:69b9S93kHT979Iw3rvev89",
    albumOfTrack: { coverArt: { sources: [] } },
    artists: {
      items: [
        { profile: { name: "WRLD" } },
        { profile: { name: "Richard Caddock" } },
      ],
    },
  };
  const searchTerm = `${result.title} ${result.artist}`;
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, {
    includeSearchTracksDefinition: false,
    results: [result],
    spotifyTrackSearchResults: { [searchTerm]: [spotifyTrack] },
  });

  await app.run();

  assert.equal(app.rows[0].dataset.uri, spotifyTrack.uri);
  const searches = app.graphqlRequests.filter(
    ({ variables }) => variables.searchTerm === searchTerm,
  );
  assert.deepEqual(searches.map(({ variables }) => variables.limit), [5, 20]);
  assert.equal(searches[1].definition.name, "searchTracks");
  assert.equal(
    searches[1].definition.sha256Hash,
    "59ee4a659c32e9ad894a71308207594a65ba67bb6b632b183abe97303a51fa55",
  );
});

test("matches combined credits without splitting punctuation inside artist names", async () => {
  const result = {
    title: "Potato Salad",
    artist: "Tyler, The Creator & A$AP Rocky",
  };
  const spotifyTrack = {
    __typename: "Track",
    name: result.title,
    uri: "spotify:track:combined",
    albumOfTrack: { coverArt: { sources: [] } },
    artists: {
      items: [
        { profile: { name: "Tyler, The Creator" } },
        { profile: { name: "A$AP Rocky" } },
      ],
    },
  };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, {
    results: [result],
    spotifyTrackSearchResults: {
      [`${result.title} ${result.artist}`]: [spotifyTrack],
    },
  });

  await app.run();

  assert.equal(app.rows[0].dataset.uri, spotifyTrack.uri);
});

test("does not persist unresolved Spotify searches", async () => {
  const storage = new Map();
  const result = { title: "Catalog Miss", artist: "Unknown Artist" };
  const fetchImpl = async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  };
  const first = loadExtension(fetchImpl, { results: [result], storage });

  await first.run();
  await new Promise((resolve) => setTimeout(resolve, 150));

  const persisted = JSON.parse(storage.get("soundalike:spicetify-cache:v9"));
  const cacheId = "result:catalog miss::unknown artist";
  assert.equal(Object.hasOwn(persisted.spotifyTracks, cacheId), false);

  const second = loadExtension(async (url) => {
    throw new Error(`unexpected network request: ${url}`);
  }, { results: [result], storage });
  await second.run();

  assert.equal(
    second.graphqlRequests.filter(({ variables }) => variables.searchTerm).length,
    2,
  );
});

test("invalidates legacy negative caches before resolving a later Spotify match", async () => {
  const result = { title: "Recovered Song", artist: "Recovered Artist" };
  const cacheId = "result:recovered song::recovered artist";
  const storage = new Map([[
    "soundalike:spicetify-cache:v4",
    JSON.stringify({
      recommendations: {},
      spotifyTracks: {
        [cacheId]: {
          value: null,
          cachedAt: Date.now(),
          lastUsedAt: Date.now(),
        },
      },
    }),
  ]]);
  const spotifyTrack = {
    __typename: "Track",
    name: result.title,
    uri: "spotify:track:recovered",
    albumOfTrack: { coverArt: { sources: [] } },
    artists: { items: [{ profile: { name: result.artist } }] },
  };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, {
    results: [result],
    spotifyTrackSearchResults: {
      [`${result.title} ${result.artist}`]: [spotifyTrack],
    },
    storage,
  });

  await app.run();

  assert.equal(storage.has("soundalike:spicetify-cache:v4"), false);
  assert.equal(app.rows[0].dataset.uri, spotifyTrack.uri);
});

test("restores cached results when navigating back to the Soundalike page", async () => {
  const result = { title: "Take My Breath", artist: "The Weeknd" };
  const spotifyTrack = {
    __typename: "Track",
    name: result.title,
    uri: "spotify:track:verified",
    albumOfTrack: { coverArt: { sources: [] } },
    artists: { items: [{ profile: { name: result.artist } }] },
  };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, {
    nativeMenus: true,
    results: [result],
    spotifyTrack,
  });

  const firstPage = await app.run();
  app.navigate("/home");
  assert.equal(app.currentPage, undefined);

  app.navigate("/soundalike");
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.ok(app.currentPage);
  assert.equal(firstPage.innerHTML, app.currentPage.innerHTML);
  assert.equal(app.rows[0].dataset.uri, spotifyTrack.uri);
  assert.deepEqual(app.nativeChildren, [{ id: "spotify-owned-content" }]);
});

test("opens the results page without waiting for related-artist context", async () => {
  const relatedArtists = deferred();
  const result = { title: "Fast Result", artist: "Fast Artist" };
  const spotifyTrack = {
    __typename: "Track",
    name: result.title,
    uri: "spotify:track:fast-result",
    albumOfTrack: {
      name: "Fast Album",
      uri: "spotify:album:fast",
      coverArt: {
        sources: [{ url: "https://i.scdn.co/image/fast", width: 64 }],
      },
    },
    artists: {
      items: [{
        uri: "spotify:artist:fast",
        profile: { name: result.artist },
      }],
    },
  };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, {
    results: [result],
    seedTrack: {
      __typename: "Track",
      name: "Blinding Lights",
      uri: "spotify:track:test",
      firstArtist: {
        items: [{
          uri: "spotify:artist:seed",
          profile: { name: "The Weeknd" },
        }],
      },
      albumOfTrack: { coverArt: { sources: [] } },
    },
    spotifyTrack,
    languageByTrackId: {
      test: "en",
      "fast-result": "en",
    },
    beforeGraphqlRequest(definition) {
      return definition?.name === "queryArtistRelated"
        ? relatedArtists.promise
        : undefined;
    },
  });

  const run = app.run();
  await new Promise((resolve) => setTimeout(resolve, 50));
  const navigatedBeforeRelatedArtists = app.history.at(-1) === "/soundalike";
  relatedArtists.resolve();
  await run;
  await waitFor(() => app.languageLoading.hidden);

  assert.equal(navigatedBeforeRelatedArtists, true);
  assert.match(app.logs.join("\n"), /results page ready in \d+ ms/);
});

test("reveals verified rows progressively and skips redundant detail lookups", async () => {
  const delayedSearch = deferred();
  const results = [
    { title: "Ready First", artist: "Ready Artist" },
    { title: "Delayed Second", artist: "Delayed Artist" },
  ];
  const spotifyTracks = Object.fromEntries(results.map((result, index) => [
    `${result.title} ${result.artist}`,
    {
      __typename: "Track",
      name: result.title,
      uri: `spotify:track:progressive${index}`,
      albumOfTrack: {
        name: `Album ${index}`,
        uri: `spotify:album:progressive${index}`,
        coverArt: {
          sources: [{
            url: `https://i.scdn.co/image/progressive${index}`,
            width: 64,
          }],
        },
      },
      artists: {
        items: [{
          uri: `spotify:artist:progressive${index}`,
          profile: { name: result.artist },
        }],
      },
    },
  ]));
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results });
  }, {
    results,
    seedTrack: {
      __typename: "Track",
      name: "Blinding Lights",
      uri: "spotify:track:test",
      firstArtist: {
        items: [{
          uri: "spotify:artist:seed",
          profile: { name: "The Weeknd" },
        }],
      },
      albumOfTrack: { coverArt: { sources: [] } },
    },
    spotifyTracks,
    languageByTrackId: {
      test: "en",
      progressive0: "en",
      progressive1: "en",
    },
    beforeGraphqlRequest(definition, variables) {
      return definition?.name === "searchModalResults" &&
          variables?.searchTerm === "Delayed Second Delayed Artist"
        ? delayedSearch.promise
        : undefined;
    },
  });

  await app.run();
  await waitFor(() => app.rows[0].hidden === false);

  assert.equal(app.rows[1].hidden, true);
  assert.equal(app.languageLoading.hidden, false);

  delayedSearch.resolve();
  await waitFor(() => app.languageLoading.hidden);

  assert.equal(app.rows[1].hidden, false);
  assert.equal(
    app.graphqlRequests.filter(({ definition }) => definition?.name === "getTrack")
      .length,
    1,
    "complete search metadata should avoid per-result detail requests",
  );
  assert.match(app.logs.join("\n"), /Spotify metadata settled in \d+ ms/);
});

test("shows model-order rows immediately when seed language is unavailable", async () => {
  const delayedSearch = deferred();
  const result = { title: "No Gate Result", artist: "No Gate Artist" };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, {
    results: [result],
    seedTrack: {
      __typename: "Track",
      name: "Instrumental Seed",
      uri: "spotify:track:test",
      firstArtist: {
        items: [{
          uri: "spotify:artist:seed",
          profile: { name: "Seed Artist" },
        }],
      },
      albumOfTrack: { coverArt: { sources: [] } },
    },
    beforeGraphqlRequest(definition, variables) {
      return definition?.name === "searchModalResults" && variables?.searchTerm
        ? delayedSearch.promise
        : undefined;
    },
  });

  await app.run();

  assert.equal(app.rows[0].hidden, false);
  assert.equal(app.languageLoading.hidden, false);

  delayedSearch.resolve();
  await waitFor(() => app.languageLoading.hidden);
});

test("strictly filters cross-language and unavailable-language results", async () => {
  const results = [
    { title: "Même amour", artist: "Artiste Français" },
    { title: "English Song", artist: "English Artist" },
    { title: "Sans paroles", artist: "Artiste Inconnu" },
  ];
  const spotifyTracks = Object.fromEntries(results.map((result, index) => [
    `${result.title} ${result.artist}`,
    {
      __typename: "Track",
      name: result.title,
      uri: `spotify:track:result${index}`,
      albumOfTrack: { coverArt: { sources: [] } },
      artists: { items: [{ profile: { name: result.artist } }] },
    },
  ]));
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results });
  }, {
    results,
    spotifyTracks,
    languageByTrackId: {
      test: "fr",
      result0: "fr",
      result1: "en",
    },
  });

  await app.run();
  await new Promise((resolve) => setTimeout(resolve, 450));

  assert.match(app.languageStatus.textContent, /French lyrics/);
  assert.equal(app.cosmosRequests.length, 5);
  assert.equal(app.rows[0].hidden, false);
  assert.equal(app.rows[1].hidden, true);
  assert.equal(app.rows[2].hidden, true);
  assert.equal(app.languageLoading.hidden, true);
  assert.equal(
    (app.currentPage.innerHTML.match(/class="sa-row"[^>]* hidden/g) || []).length,
    3,
  );
  assert.match(app.languageStatus.textContent, /1 exact match/);
  assert.match(app.languageStatus.textContent, /1 different hidden/);
  assert.match(app.languageStatus.textContent, /1 no-lyrics hidden/);
});

test("retries transient lyrics misses before hiding a candidate", async () => {
  const result = { title: "Recovered Song", artist: "Related Artist" };
  const spotifyTrack = {
    __typename: "Track",
    name: result.title,
    uri: "spotify:track:result0",
    albumOfTrack: { coverArt: { sources: [] } },
    artists: {
      items: [{
        uri: "spotify:artist:related",
        profile: { name: result.artist },
      }],
    },
  };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, {
    results: [result],
    spotifyTrack,
    languageByTrackId: {
      test: "en",
      result0: [null, "en"],
    },
  });

  await app.run();
  await new Promise((resolve) => setTimeout(resolve, 450));

  assert.equal(app.rows[0].hidden, false);
  assert.equal(app.cosmosRequests.length, 3);
  assert.match(app.languageStatus.textContent, /1 exact match in top 1/);
});

test("does not persist failed language lookups as unavailable", async () => {
  const storage = new Map();
  const result = { title: "Retry Song", artist: "Retry Artist" };
  const spotifyTrack = {
    __typename: "Track",
    name: result.title,
    uri: "spotify:track:result0",
    albumOfTrack: { coverArt: { sources: [] } },
    artists: { items: [{ profile: { name: result.artist } }] },
  };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, {
    results: [result],
    spotifyTrack,
    storage,
    languageByTrackId: {
      test: "en",
      result0: [
        { error: "temporary failure" },
        { error: "temporary failure" },
        "en",
      ],
    },
  });

  await app.run();
  await new Promise((resolve) => setTimeout(resolve, 450));
  assert.equal(app.rows[0].hidden, true);
  assert.match(app.languageStatus.textContent, /1 checks failed/);
  await new Promise((resolve) => setTimeout(resolve, 150));
  const firstCache = JSON.parse(storage.get("soundalike:spicetify-cache:v9"));
  const cacheId = "result:retry song::retry artist";
  assert.equal(
    Object.hasOwn(firstCache.spotifyTracks[cacheId].value, "soundalikeLanguage"),
    false,
  );

  await app.run();
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(app.rows[0].hidden, false);
  assert.equal(app.cosmosRequests.length, 4);
});

test("prioritizes related artists only inside the original quality head", async () => {
  const results = [
    { title: "Unrelated One", artist: "Unrelated Artist" },
    { title: "Related One", artist: "Related Artist" },
    ...Array.from({ length: 18 }, (_, index) => ({
      title: `Head ${index}`,
      artist: `Head Artist ${index}`,
    })),
    { title: "Related Tail", artist: "Related Artist" },
  ];
  const spotifyTracks = Object.fromEntries(results.map((result, index) => [
    `${result.title} ${result.artist}`,
    {
      __typename: "Track",
      name: result.title,
      uri: `spotify:track:result${index}`,
      albumOfTrack: { coverArt: { sources: [] } },
      artists: {
        items: [{
          uri: index === 1 || index === 20
            ? "spotify:artist:related"
            : `spotify:artist:unrelated${index}`,
          profile: { name: result.artist },
        }],
      },
    },
  ]));
  const languageByTrackId = Object.fromEntries([
    ["test", "en"],
    ...results.map((_, index) => [`result${index}`, "en"]),
  ]);
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results });
  }, {
    results,
    seedTrack: {
      __typename: "Track",
      name: "Blinding Lights",
      uri: "spotify:track:test",
      firstArtist: {
        items: [{
          uri: "spotify:artist:seed",
          profile: { name: "The Weeknd" },
        }],
      },
      albumOfTrack: { coverArt: { sources: [] } },
    },
    spotifyTracks,
    languageByTrackId,
    playerApi: true,
    relatedArtists: [{
      id: "related",
      uri: "spotify:artist:related",
      profile: { name: "Related Artist" },
    }],
  });

  await app.run();
  await new Promise((resolve) => setTimeout(resolve, 150));

  assert.equal(
    app.graphqlRequests.some(
      ({ definition }) => definition?.name === "queryArtistRelated",
    ),
    true,
  );
  assert.equal(app.rows[1].hidden, false);
  assert.equal(app.rows[1].style.order, "1");
  assert.equal(app.rows[0].style.order, "2");
  assert.equal(app.rows[20].hidden, true);
  assert.match(app.languageStatus.textContent, /1 related prioritized/);

  // Playing a row follows the order on screen, not the model order.
  await findElement(
    app.rows[0].tree,
    (node) => node.props?.className === "sa-row-content",
  ).props.onDoubleClick();
  const [play] = JSON.parse(JSON.stringify(app.contextPlays));
  assert.deepEqual(
    play.context.pages[0].items.map((item) => item.uri),
    [1, 0, ...Array.from({ length: 18 }, (_, index) => index + 2)]
      .map((index) => `spotify:track:result${index}`),
  );
  assert.deepEqual(play.options, { skipTo: { index: 1, uri: "spotify:track:result0" } });
});

test("reuses persisted recommendations and Spotify metadata on repeated tracks", async () => {
  const storage = new Map();
  storage.set("soundalike:spicetify-cache:v2", "{\"stale\":true}");
  storage.set("soundalike:spicetify-cache:v3", "{\"oversized\":true}");
  storage.set("soundalike:spicetify-cache:v4", "{\"negative\":true}");
  storage.set("soundalike:spicetify-cache:v5", "{\"permissive\":true}");
  storage.set("soundalike:spicetify-cache:v6", "{\"deepTail\":true}");
  storage.set("soundalike:spicetify-cache:v7", "{\"compatibility\":true}");
  storage.set("soundalike:spicetify-cache:v8", "{\"ranking\":true}");
  const result = { title: "Take My Breath", artist: "The Weeknd", bpm: 122 };
  const spotifyTrack = {
    __typename: "Track",
    name: result.title,
    uri: "spotify:track:verified",
    albumOfTrack: {
      name: "Dawn FM",
      uri: "spotify:album:verified",
      coverArt: { sources: [] },
    },
    artists: {
      items: [{
        profile: { name: result.artist },
        debugPayload: "x".repeat(50000),
      }],
    },
  };
  const urls = [];
  const first = loadExtension(async (url) => {
    urls.push(url);
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, {
    nativeMenus: true,
    results: [result],
    spotifyTrack,
    storage,
  });
  assert.equal(storage.has("soundalike:spicetify-cache:v2"), false);
  assert.equal(storage.has("soundalike:spicetify-cache:v3"), false);
  assert.equal(storage.has("soundalike:spicetify-cache:v4"), false);
  assert.equal(storage.has("soundalike:spicetify-cache:v5"), false);
  assert.equal(storage.has("soundalike:spicetify-cache:v6"), false);
  assert.equal(storage.has("soundalike:spicetify-cache:v7"), false);
  assert.equal(storage.has("soundalike:spicetify-cache:v8"), false);

  await first.run();
  await new Promise((resolve) => setTimeout(resolve, 250));
  assert.equal(
    urls.filter((url) => url.includes("/api/spicetify_recommend")).length,
    1,
  );
  assert.equal(
    urls.some((url) => url.includes("ranking_policy=model-quality-v1")),
    true,
  );
  const persisted = JSON.parse(storage.get("soundalike:spicetify-cache:v9"));
  assert.ok(storage.get("soundalike:spicetify-cache:v9").length < 10000);
  assert.ok(persisted.spotifyTracks["spotify:track:test"]);

  const second = loadExtension(async (url) => {
    throw new Error(`unexpected network request: ${url}`);
  }, {
    nativeMenus: true,
    results: [result],
    spotifyTrack,
    storage,
  });
  await second.run();

  assert.deepEqual(second.graphqlRequests, []);
  assert.equal(second.rows[0].dataset.uri, spotifyTrack.uri);
  assert.equal(second.currentPage !== undefined, true);
});

test("offers feedback only after filtering settles and sends displayed order only", async () => {
  const results = [
    { title: "Model First", artist: "Artist One" },
    { title: "Related First", artist: "Related Artist" },
    { title: "French Hidden", artist: "Artiste Trois" },
  ];
  const spotifyTracks = Object.fromEntries(results.map((result, index) => [
    `${result.title} ${result.artist}`,
    {
      __typename: "Track",
      name: result.title,
      uri: `spotify:track:feedback${index}`,
      albumOfTrack: { coverArt: { sources: [] } },
      artists: {
        items: [{
          uri: index === 1
            ? "spotify:artist:related-feedback"
            : `spotify:artist:feedback${index}`,
          profile: { name: result.artist },
        }],
      },
    },
  ]));
  const feedbackRequests = [];
  const app = loadExtension(async (url, options) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    if (url.endsWith("/api/spicetify-feedback")) {
      feedbackRequests.push(options);
      return response(200, { receipt_sha256: "a".repeat(64) });
    }
    return response(200, {
      ...recommendation,
      index_version: "index-2026.07.11-dual-sonic64",
      results,
    });
  }, {
    results,
    seedTrack: {
      __typename: "Track",
      name: "Blinding Lights",
      uri: "spotify:track:test",
      firstArtist: {
        items: [{
          uri: "spotify:artist:seed-feedback",
          profile: { name: "The Weeknd" },
        }],
      },
      albumOfTrack: { coverArt: { sources: [] } },
    },
    spotifyTracks,
    languageByTrackId: {
      test: "en",
      feedback0: [null, "en"],
      feedback1: "en",
      feedback2: "fr",
    },
    relatedArtists: [{
      id: "related-feedback",
      uri: "spotify:artist:related-feedback",
      profile: { name: "Related Artist" },
    }],
  });

  await app.run();
  assert.equal(app.feedback.panel.hidden, true);
  assert.equal(feedbackRequests.length, 0, "feedback must never auto-submit");
  await new Promise((resolve) => setTimeout(resolve, 450));
  assert.equal(app.feedback.panel.hidden, false);

  app.feedback.ratings[1].checked = true;
  app.feedback.ratings[1].onchange();
  assert.equal(app.feedback.details.hidden, false);
  app.feedback.reasons[0].checked = true;
  app.feedback.reasons[0].onchange();
  app.feedback.reasons[2].checked = true;
  app.feedback.reasons[2].onchange();
  app.feedback.note.value = "Tempo drifted after the first result.";
  app.feedback.note.oninput();
  await app.feedback.send.onclick();

  assert.equal(feedbackRequests.length, 1);
  const sent = JSON.parse(feedbackRequests[0].body);
  assert.deepEqual(sent.seed, {
    title: "Blinding Lights",
    artist: "The Weeknd",
  });
  assert.deepEqual(sent.displayed_results, [
    { position: 1, title: "Related First", artist: "Related Artist" },
    { position: 2, title: "Model First", artist: "Artist One" },
  ]);
  assert.equal(
    sent.displayed_results.some((row) => row.title === "French Hidden"),
    false,
  );
  assert.equal(sent.method, "dual_sonic64_guardrail");
  assert.equal(sent.index_version, "index-2026.07.11-dual-sonic64");
  assert.equal(sent.api_version, "4");
  assert.equal(sent.language_policy, "spotify-lyrics-strict-v2");
  assert.equal(
    sent.selection_policy,
    "top-20-strict-language-related-artist-model-quality-v1",
  );
  assert.equal(sent.source, "hosted");
  assert.equal(sent.selection, "mixed");
  assert.deepEqual(sent.reasons, ["style", "tempo"]);
  assert.equal(sent.note, "Tempo drifted after the first result.");
  for (const forbidden of [
    "account",
    "credentials",
    "headers",
    "history",
    "hidden_candidates",
    "ip",
    "library",
  ]) {
    assert.equal(Object.hasOwn(sent, forbidden), false);
  }
  assert.match(sent.install_nonce, /^[a-f0-9]{32}$/);
  assert.match(sent.session_nonce, /^[a-f0-9]{32}$/);
  assert.match(app.feedback.status.textContent, /feedback received.*Receipt a{12}/);
  assert.equal(app.feedback.send.hidden, true);
  assert.equal(app.feedback.dismiss.hidden, true);
});

test("Audio only keeps model order and tags its feedback with that mode", async () => {
  const results = [
    { title: "Model First", artist: "Artist One" },
    { title: "Related First", artist: "Related Artist" },
  ];
  const spotifyTracks = Object.fromEntries(results.map((result, index) => [
    `${result.title} ${result.artist}`,
    {
      __typename: "Track",
      name: result.title,
      uri: `spotify:track:feedback${index}`,
      albumOfTrack: { coverArt: { sources: [] } },
      artists: {
        items: [{
          uri: index === 1
            ? "spotify:artist:related-feedback"
            : `spotify:artist:feedback${index}`,
          profile: { name: result.artist },
        }],
      },
    },
  ]));
  const feedbackRequests = [];
  const app = loadExtension(async (url, options) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    if (url.endsWith("/api/spicetify-feedback")) {
      feedbackRequests.push(options);
      return response(200, { receipt_sha256: "a".repeat(64) });
    }
    return response(200, { ...recommendation, results });
  }, {
    results,
    storage: new Map([["soundalike:audio-only:v1", "true"]]),
    spotifyTracks,
    languageByTrackId: { test: "en", feedback0: "en", feedback1: "en" },
    relatedArtists: [{
      id: "related-feedback",
      uri: "spotify:artist:related-feedback",
      profile: { name: "Related Artist" },
    }],
  });

  await app.run();
  await waitFor(() => app.feedback.panel.hidden === false, 1000);
  const html = app.currentPage.innerHTML;
  assert.match(html, /<span class="sa-tag">V5 strict<\/span>/);
  assert.doesNotMatch(html, /artist context/);
  assert.match(html, /aria-pressed="true" title="[^"]+">Audio only/);
  assert.doesNotMatch(app.languageStatus.textContent, /related prioritized/);

  app.feedback.ratings[0].checked = true;
  app.feedback.ratings[0].onchange();
  await app.feedback.send.onclick();
  assert.equal(feedbackRequests.length, 1);
  const sent = JSON.parse(feedbackRequests[0].body);
  assert.deepEqual(sent.displayed_results, [
    { position: 1, title: "Model First", artist: "Artist One" },
    { position: 2, title: "Related First", artist: "Related Artist" },
  ]);
  assert.equal(
    sent.selection_policy,
    "top-20-strict-language-audio-only-model-quality-v1",
  );
});

test("reveals optional details conditionally and caps reasons and note", async () => {
  const result = { title: "Candidate", artist: "Artist" };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, { results: [result] });

  await app.run();
  assert.equal(app.feedback.panel.hidden, false);
  assert.equal(app.feedback.details.hidden, true);
  assert.equal(app.feedback.send.disabled, true);

  app.feedback.ratings[2].checked = true;
  app.feedback.ratings[2].onchange();
  assert.equal(app.feedback.details.hidden, false);
  for (const reason of app.feedback.reasons.slice(0, 2)) {
    reason.checked = true;
    reason.onchange();
  }
  assert.equal(app.feedback.reasons[2].disabled, true);
  app.feedback.reasons[2].checked = true;
  app.feedback.reasons[2].onchange();
  assert.equal(app.feedback.reasons[2].checked, false);
  assert.match(app.feedback.status.textContent, /up to two/);

  app.feedback.note.value = "x".repeat(300);
  app.feedback.note.oninput();
  assert.equal(app.feedback.note.value.length, 280);
  assert.equal(app.feedback.count.textContent, "280/280");

  app.feedback.ratings.forEach((rating) => {
    rating.checked = rating.value === "good";
  });
  app.feedback.ratings[0].onchange();
  assert.equal(app.feedback.details.hidden, true);
  assert.equal(app.feedback.reasons.some((reason) => reason.checked), false);
  assert.equal(app.feedback.note.value, "");
});

test("keeps failed feedback retryable and asks again after successful feedback", async () => {
  const result = { title: "Candidate", artist: "Artist" };
  const feedbackBodies = [];
  const storage = new Map();
  const fetchImpl = async (url, options) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    if (url.endsWith("/api/spicetify-feedback")) {
      feedbackBodies.push(options.body);
      return feedbackBodies.length === 1
        ? response(503, { error: "storage unavailable" })
        : response(200, { receipt_sha256: "b".repeat(64) });
    }
    return response(200, { ...recommendation, results: [result] });
  };
  const app = loadExtension(fetchImpl, { results: [result], storage });

  await app.run();
  app.feedback.ratings[0].checked = true;
  app.feedback.ratings[0].onchange();
  await app.feedback.send.onclick();
  assert.equal(app.feedback.send.hidden, false);
  assert.equal(app.feedback.send.disabled, false);
  assert.equal(app.feedback.send.textContent, "Retry feedback");
  assert.match(app.feedback.status.textContent, /retry/);
  assert.equal(
    app.feedback.status.classList.contains("sa-feedback-error"),
    true,
  );
  assert.equal(storage.has("soundalike:feedback-preference:v2"), false);

  await app.feedback.send.onclick();
  assert.equal(feedbackBodies.length, 2);
  assert.equal(feedbackBodies[0], feedbackBodies[1]);
  assert.equal(app.feedback.send.hidden, true);
  const later = loadExtension(fetchImpl, { results: [result], storage });
  await later.run();
  assert.equal(later.feedback.panel.hidden, false);
});

test("asks after the second dismissal and keeps showing after Yes", async () => {
  const storage = new Map();
  const result = { title: "Candidate", artist: "Artist" };
  const feedbackUrls = [];
  const fetchImpl = async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    if (url.endsWith("/api/spicetify-feedback")) feedbackUrls.push(url);
    return response(200, { ...recommendation, results: [result] });
  };
  const first = loadExtension(fetchImpl, { results: [result], storage });
  await first.run();
  assert.equal(first.feedback.panel.hidden, false);
  first.feedback.dismiss.onclick();
  assert.equal(first.feedback.panel.hidden, true);
  assert.deepEqual(
    JSON.parse(storage.get("soundalike:feedback-preference:v2")),
    { dismissals: 1, showAgain: null },
  );
  assert.equal(feedbackUrls.length, 0);

  const second = loadExtension(fetchImpl, { results: [result], storage });
  await second.run();
  assert.equal(second.feedback.panel.hidden, false);
  second.feedback.dismiss.onclick();
  assert.equal(second.feedback.panel.hidden, false);
  assert.equal(second.feedback.question.hidden, true);
  assert.equal(second.feedback.actions.hidden, true);
  assert.equal(second.feedback.preference.hidden, false);
  second.feedback.keepShowing.onclick();
  assert.equal(second.feedback.panel.hidden, true);
  assert.deepEqual(
    JSON.parse(storage.get("soundalike:feedback-preference:v2")),
    { dismissals: 2, showAgain: true },
  );

  const third = loadExtension(fetchImpl, { results: [result], storage });
  await third.run();
  assert.equal(third.feedback.panel.hidden, false);
  third.feedback.dismiss.onclick();
  assert.equal(third.feedback.panel.hidden, true);
  assert.equal(feedbackUrls.length, 0);
});

test("stops future surveys when No is chosen after the second dismissal", async () => {
  const storage = new Map();
  const result = { title: "Candidate", artist: "Artist" };
  const fetchImpl = async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  };

  const first = loadExtension(fetchImpl, { results: [result], storage });
  await first.run();
  first.feedback.dismiss.onclick();

  const second = loadExtension(fetchImpl, { results: [result], storage });
  await second.run();
  second.feedback.dismiss.onclick();
  second.feedback.stopShowing.onclick();
  assert.deepEqual(
    JSON.parse(storage.get("soundalike:feedback-preference:v2")),
    { dismissals: 2, showAgain: false },
  );

  const third = loadExtension(fetchImpl, { results: [result], storage });
  await third.run();
  assert.equal(third.feedback.panel.hidden, true);
});

test("removes legacy cooldowns and shows the survey again", async () => {
  const storage = new Map([[
    "soundalike:feedback-suppression:v1",
    JSON.stringify({ outcome: "dismissed", at: Date.now() }),
  ]]);
  const result = { title: "Candidate", artist: "Artist" };
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, { ...recommendation, results: [result] });
  }, { results: [result], storage });

  await app.run();

  assert.equal(storage.has("soundalike:feedback-suppression:v1"), false);
  assert.equal(app.feedback.panel.hidden, false);
});

test("feedback records local and legacy API sources accurately", async () => {
  const result = { title: "Candidate", artist: "Artist" };
  for (const mode of ["local", "legacy"]) {
    let payload;
    const app = loadExtension(async (url, options) => {
      if (url.endsWith("/api/spicetify-feedback")) {
        payload = JSON.parse(options.body);
        return response(200, { receipt_sha256: "c".repeat(64) });
      }
      if (url.endsWith("/health")) {
        if (mode === "local") return response(200, { ok: true });
        throw new TypeError("connection refused");
      }
      if (mode === "legacy" && url.includes("/api/spicetify_recommend")) {
        return response(404, { error: "not found" });
      }
      return response(200, { ...recommendation, results: [result] });
    }, { results: [result] });
    await app.run();
    app.feedback.ratings[0].checked = true;
    app.feedback.ratings[0].onchange();
    await app.feedback.send.onclick();
    assert.equal(payload.source, mode === "local" ? "local" : "hosted");
    assert.equal(payload.api_version, mode);
  }
});

test("feedback markup is inline and exposes accessible form semantics", () => {
  assert.match(
    extensionSource,
    /<section class="sa-feedback" hidden aria-labelledby="sa-feedback-question">/,
  );
  assert.match(
    extensionSource,
    /<legend id="sa-feedback-question">How close were these matches\?<\/legend>/,
  );
  assert.match(
    extensionSource,
    /Do you want this survey to keep showing after future searches\?/,
  );
  assert.match(
    extensionSource,
    /class="sa-feedback-keep-showing" type="button">Yes<\/button>/,
  );
  assert.match(
    extensionSource,
    /class="sa-feedback-stop-showing" type="button">No<\/button>/,
  );
  assert.equal(
    (extensionSource.match(/name="sa-feedback-rating" value=/g) || []).length,
    3,
  );
  assert.equal(
    (extensionSource.match(/name="sa-feedback-reason" value=/g) || []).length,
    5,
  );
  assert.match(extensionSource, /maxlength="280"/);
  assert.match(extensionSource, /Please don’t include personal information\./);
  assert.match(
    extensionSource,
    /class="sa-feedback-status" role="status" aria-live="polite"/,
  );
  assert.equal(extensionSource.includes("dialog"), false);
});

const bestSeedQuery = {
  id: 908604612,
  title: "Blinding Lights",
  artist: "The Weeknd",
  source: "catalog",
};

const bestFixture = [
  {
    title: "Save Your Tears",
    artist: "The Weeknd",
    ranks: { melody: 1, samples: 3, "<b>": 2, sonic: 0 },
  },
  { title: "Chanson Proche", artist: "Artiste Deux", ranks: { samples: 2 } },
  { title: " ", artist: "Nobody", ranks: { melody: 4 } },
];

// Best matches from a server without the main list, listener picks and all.
const listenerBestFixture = [
  { ...bestFixture[0], basis: "bogus" },
  { ...bestFixture[1], basis: "listeners" },
  { ...bestFixture[2], basis: "audio" },
];

const soundsFixture = [
  { title: "Take My Breath", artist: "The Weeknd", bpm: 121.7 },
];

const bestCacheKey = "best:anysong-main-consensus-v17:listeners:same:spotify:track:test";

function bestMatchesBody(best = bestFixture, overrides = {}) {
  return {
    ok: true,
    cached: false,
    query: bestSeedQuery,
    results: { best, melody: [], samples: [], sonic: [] },
    timings_ms: { total: 2345 },
    ...overrides,
  };
}

// A server with the main list. Its audio head's rows keep the channel ranks
// that put them there; the sound order's rows don't. Listeners also play holds
// other artists' songs. Blank titles are dropped, as in Best matches.
const mainFixture = [
  { id: 31, title: "Save Your Tears", artist: "The Weeknd", basis: "audio",
    ranks: { melody: 1, samples: 3 } },
  { id: 32, title: "Chanson Proche", artist: "Artiste Deux", basis: "sound",
    ranks: { sonic: 2 } },
  { id: 33, title: " ", artist: "Nobody", basis: "sound", ranks: { sonic: 5 } },
];

const listenersFixture = [
  { id: 41, title: "Take My Breath", artist: "The Weeknd", basis: "listeners" },
  { id: 42, title: "Chanson Proche", artist: "Artiste Deux", basis: "listeners" },
  { id: 43, title: " ", artist: "Nobody", basis: "listeners" },
];

function mainMatchesBody(langMode = "same", lists = {}) {
  return bestMatchesBody(bestFixture, {
    query: {
      ...bestSeedQuery,
      language: "en",
      language_mode: langMode,
      hidden: 2,
      scene: "on",
    },
    results: {
      best: listenerBestFixture,
      main: mainFixture,
      listeners: listenersFixture,
      vibe: [{ id: 61, title: "Vibe Only", artist: "Somebody" }],
      sounds: [{ id: 62, title: "Sounds Only", artist: "Somebody" }],
      melody: [],
      samples: [],
      sonic: [],
      ...lists,
    },
  });
}

const mainFetch = async (url) =>
  response(200, mainMatchesBody(new URL(url).searchParams.get("lang")));

// What the server sends with Audio only, or for an artist without listener
// data: the main list and no Listeners also play.
function withoutListeners(body) {
  delete body.results.listeners;
  return body;
}

function spotifyTrackFixture(title, artist, id) {
  return {
    __typename: "Track",
    name: title,
    uri: `spotify:track:${id}`,
    albumOfTrack: {
      name: `${title} (Single)`,
      uri: `spotify:album:${id}`,
      coverArt: {
        sources: [{ url: `https://i.scdn.co/image/${id}`, width: 300 }],
      },
    },
    artists: {
      items: [{ uri: `spotify:artist:${id}`, profile: { name: artist } }],
    },
  };
}

// Both lists succeed unless a test overrides them. Every track has a known
// lyrics language, so no lookup waits for a retry.
function loadBestMatchesExtension({
  bestFetch = async () => response(200, bestMatchesBody()),
  soundsResponse = async () =>
    response(200, { ...recommendation, results: soundsFixture }),
  localCompanion = false,
  ...options
} = {}) {
  const urls = [];
  const app = loadExtension(async (url) => {
    urls.push(url);
    if (url.endsWith("/health")) {
      if (localCompanion) return response(200, { ok: true });
      throw new TypeError("connection refused");
    }
    return soundsResponse(url);
  }, {
    results: bestFixture,
    spotifyTracks: {
      "Save Your Tears The Weeknd":
        spotifyTrackFixture("Save Your Tears", "The Weeknd", "best0"),
      "Chanson Proche Artiste Deux":
        spotifyTrackFixture("Chanson Proche", "Artiste Deux", "best1"),
      "Take My Breath The Weeknd":
        spotifyTrackFixture("Take My Breath", "The Weeknd", "sounds0"),
    },
    languageByTrackId: { test: "en", best0: "en", best1: "fr", sounds0: "en" },
    bestFetch,
    ...options,
  });
  return Object.assign(app, { urls });
}

function hasLog(app, text) {
  return app.logs.some((line) => line.includes(text));
}

function errorNotifications(app) {
  return app.notifications.filter(([, isError]) => isError === true);
}

// The page from the tab panel on, leaving out the tab labels.
function panelOf(html) {
  const at = html.indexOf('class="sa-panel');
  assert.ok(at >= 0, "the page has a tab panel");
  return html.slice(at);
}

const noPreview = () => response(404, { ok: false, error: "not found" });
const hostedMiss = async () => response(422, {
  ok: false,
  error: "This track is not in the hosted library.",
});

test("sends the seed's ISRC from Spotify's metadata service", async () => {
  const app = loadBestMatchesExtension({ isrc: { metadata: "usum7 1703861" } });

  await app.run();
  await waitFor(() => app.bestRequests.length === 1);

  const bestUrl = new URL(app.bestRequests[0]);
  assert.equal(bestUrl.searchParams.get("isrc"), "USUM71703861");
  assert.equal(bestUrl.searchParams.get("title"), "Blinding Lights");
  // "test" in Spotify's base 62, as the metadata service's hex id.
  assert.ok(app.isrcRequests.includes(
    "https://spclient.wg.spotify.com/metadata/4/track/000000000000000000000000006a4f35?market=from_token"));
  // Read with the client's own token, asking for JSON.
  assert.deepEqual(app.metadataRequests[0].headers, {
    Authorization: "Bearer spotify-token",
    Accept: "application/json",
  });
});

test("reads the seed's ISRC from a metadata reply that isn't JSON", async () => {
  // Protobuf as text: the "isrc" tag, a length byte, then the code.
  const app = loadBestMatchesExtension({
    isrc: {
      metadata: { text: "\n\u0010\u00e6\u0099\u00b4\u00e5\u00a4\u00a9R\u0014\n\u0004isrc\u0012\fTWK970000603\u0001" },
      webApi: new Error("unavailable"),
    },
  });

  await app.run();
  await waitFor(() => app.bestRequests.length === 1);

  assert.equal(new URL(app.bestRequests[0]).searchParams.get("isrc"), "TWK970000603");
});

test("falls back to the session's token for the metadata service", async () => {
  const app = loadBestMatchesExtension({
    isrc: { metadata: "USUM71703861" },
    authorizationFails: true,
    sessionToken: "session-token",
  });

  await app.run();
  await waitFor(() => app.bestRequests.length === 1);

  assert.equal(app.metadataRequests[0].headers.Authorization, "Bearer session-token");
  assert.equal(new URL(app.bestRequests[0]).searchParams.get("isrc"), "USUM71703861");
});

test("asks by title and artist when Spotify gives the client no token", async () => {
  const app = loadBestMatchesExtension({
    isrc: { metadata: "USUM71703861", webApi: new Error("unavailable") },
    spotifyToken: null,
  });

  await app.run();
  await waitFor(() => app.bestRequests.length === 1);

  const bestUrl = new URL(app.bestRequests[0]);
  assert.deepEqual(app.metadataRequests, []);
  assert.equal(bestUrl.searchParams.get("isrc"), null);
  assert.equal(bestUrl.searchParams.get("title"), "Blinding Lights");
  assert.equal(bestUrl.searchParams.get("artist"), "The Weeknd");
  assert.deepEqual(errorNotifications(app), []);
});

test("takes the seed's ISRC from the Web API when the metadata service fails", async () => {
  const app = loadBestMatchesExtension({
    isrc: { metadata: new Error("unavailable"), webApi: "GBARL9300135" },
  });

  await app.run();
  await waitFor(() => app.bestRequests.length === 1);

  assert.equal(new URL(app.bestRequests[0]).searchParams.get("isrc"), "GBARL9300135");
});

test("asks by title and artist when Spotify gives no usable ISRC", async () => {
  for (const metadata of ["not-an-isrc", { status: 401 }, { text: "\u0001\u0002 no code here" }]) {
    const app = loadBestMatchesExtension({
      isrc: { metadata, webApi: new Error("429") },
    });

    await app.run();
    await waitFor(() => app.bestRequests.length === 1);

    const bestUrl = new URL(app.bestRequests[0]);
    assert.equal(bestUrl.searchParams.get("isrc"), null);
    assert.equal(bestUrl.searchParams.get("artist"), "The Weeknd");
    assert.deepEqual(errorNotifications(app), []);
  }
});

test("stops waiting for the ISRC after a moment", async () => {
  const never = new Promise(() => {});
  const app = loadBestMatchesExtension({ isrc: { metadata: never, webApi: never } });
  const started = Date.now();

  await app.run();
  await waitFor(() => app.bestRequests.length === 1, 3000);

  assert.ok(Date.now() - started >= 1400);
  assert.equal(new URL(app.bestRequests[0]).searchParams.get("isrc"), null);
});

test("opens on Best matches with Listeners also play one tab away", async () => {
  const app = loadBestMatchesExtension();

  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  assert.equal(app.bestRequests.length, 1);
  const bestUrl = new URL(app.bestRequests[0]);
  assert.equal(
    `${bestUrl.origin}${bestUrl.pathname}`,
    "https://soundalike.yassin.app/api/anysong/similar",
  );
  assert.equal(bestUrl.searchParams.get("title"), "Blinding Lights");
  assert.equal(bestUrl.searchParams.get("artist"), "The Weeknd");
  assert.equal(bestUrl.searchParams.get("k"), "50");
  assert.equal(bestUrl.searchParams.get("lang"), "same");
  assert.equal(bestUrl.searchParams.get("isrc"), null);  // Spotify gave none
  assert.equal(bestUrl.searchParams.get("scene"), null);  // listener-aware by default
  // A new response format gets a new URL, so HTTP-cached older responses are skipped.
  assert.equal(
    bestUrl.searchParams.get("policy"),
    "anysong-main-consensus-v17",
  );
  // Best matches came back, so the older Sounds like service isn't asked.
  assert.deepEqual(
    app.urls.filter((url) => url.includes("/api/spicetify_recommend")),
    [],
  );
  assert.deepEqual(app.history, ["/soundalike"]);
  assert.deepEqual(errorNotifications(app), []);

  const html = app.currentPage.innerHTML;
  assert.match(html, /<div class="sa-kicker">BEST MATCHES · HOSTED LIBRARY<\/div>/);
  assert.match(html, /class="sa-panel sa-view-best"/);
  assert.match(
    html,
    /id="sa-tab-best"[^>]*aria-selected="true" tabindex="0">Best matches<\/button><button [^>]*id="sa-tab-listeners"[^>]*aria-selected="false" tabindex="-1">Listeners also play<\/button><\/div>/,
  );
  assert.doesNotMatch(html, /sa-tab-sounds/);
  // A server without the main list: its Best matches, listener picks and all.
  assert.match(html, /<span class="sa-tag">Melody \+ samples<\/span>/);
  assert.match(html, /<span class="sa-tag">In our library<\/span>/);
  assert.match(html, /<span class="sa-tag">Matched in 2\.3 s<\/span>/);
  assert.doesNotMatch(html, /Matched to/);
  assert.match(html, /<span class="sa-why"> · melody #1 · samples #3<\/span>/);
  assert.doesNotMatch(html, /&lt;b&gt;/);
  assert.equal((html.match(/<div class="sa-row"/g) || []).length, 2);
  // Rows start hidden and appear once found on Spotify.
  assert.equal((html.match(/<div class="sa-row"[^>]* hidden>/g) || []).length, 2);
  assert.match(html, /<p class="sa-list-note" role="status">Finding these songs on Spotify…<\/p>/);
  assert.equal(app.rows[0].hidden, false);
  assert.equal(app.listNote.hidden, true);
  assert.doesNotMatch(html, /<div class="sa-bpm">BPM<\/div>/);
  assert.doesNotMatch(html, /<section class="sa-feedback"/);

  const why = findElement(
    app.rows[0].tree,
    (node) => node.props?.className === "sa-why",
  );
  assert.equal(why.props.children, " · melody #1 · samples #3");
  assert.equal(
    findElement(app.rows[0].tree, (node) => node.props?.className === "sa-bpm"),
    null,
  );
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");
  // Best matches skip the lyrics-language gate.
  assert.equal(app.rows[1].hidden, false);
  assert.equal(app.rows[1].dataset.uri, "spotify:track:best1");
  assert.equal(app.feedback.panel.dataset.ready, undefined);
  assert.equal(app.feedback.panel.hidden, true);
});

// `count` hosted Best matches, "Song N" by "Artist N". Spotify has each of them
// except the indexes in `missing`.
function loadSpotifyGapsExtension({ count = 30, missing = [], ...options } = {}) {
  const best = Array.from({ length: count }, (_, index) => ({
    title: `Song ${index}`,
    artist: `Artist ${index}`,
    ranks: { melody: index + 1 },
  }));
  const spotifyTracks = {};
  const languageByTrackId = { test: "en" };
  best.forEach((song, index) => {
    if (missing.includes(index)) return;
    spotifyTracks[`${song.title} ${song.artist}`] =
      spotifyTrackFixture(song.title, song.artist, `song${index}`);
    languageByTrackId[`song${index}`] = "en";
  });
  const app = loadBestMatchesExtension({
    results: best,
    spotifyTracks,
    languageByTrackId,
    bestFetch: async () => response(200, bestMatchesBody(best)),
    ...options,
  });
  // The page draws hosted rows hidden until each one is found on Spotify.
  for (const row of app.rows) row.hidden = true;
  return app;
}

const rankOf = (row) =>
  findElement(row.tree, (node) => node.props?.className === "sa-rank")?.props.children;
const shownIndexes = (app) =>
  app.rows.filter((row) => !row.hidden).map((row) => Number(row.dataset.index));
const searchedSongs = (app) => new Set(app.graphqlRequests
  .filter(({ definition }) => definition?.name === "searchModalResults")
  .map(({ variables }) => variables.searchTerm)
  .filter((term) => term.startsWith("Song ")));
const upTo = (count, from = 1) => Array.from({ length: count }, (_, index) => index + from);

test("leaves songs Spotify doesn't have out of hosted lists and fills their places", async () => {
  const app = loadSpotifyGapsExtension({ missing: [0, 5] });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  const shown = shownIndexes(app);
  assert.deepEqual(shown, [1, 2, 3, 4, ...upTo(16, 6)]);
  assert.deepEqual(shown.map((index) => rankOf(app.rows[index])), upTo(20));
  assert.equal(app.rows[1].dataset.uri, "spotify:track:song1");
  assert.equal(app.rows[0].tree, undefined, "a song Spotify doesn't have is never drawn");
  assert.equal(app.rows[5].tree, undefined);
  assert.equal(app.listNote.hidden, false);
  assert.equal(
    app.listNote.textContent,
    "Not found on Spotify, so left out: Song 0 · Artist 0, Song 5 · Artist 5",
  );
  assert.ok(hasLog(app, "(shown 20, not on Spotify 2, failed lookups 0,"));
  // Lookups stop once 20 rows can be shown, apart from the ones in flight.
  const searched = searchedSongs(app);
  assert.ok(searched.has("Song 21 Artist 21"));
  assert.ok(searched.size <= 25, `looked up ${searched.size} songs`);

  // A left-out song still opens a Spotify search for it.
  app.listNote.children[1].onclick();
  assert.equal(app.history.at(-1), "/search/Song%200%20Artist%200");
});

test("shows a hosted row whose Spotify lookup failed in its place, with a search", async () => {
  const app = loadSpotifyGapsExtension({
    count: 3,
    async beforeGraphqlRequest(_definition, variables) {
      if (variables?.searchTerm === "Song 1 Artist 1") throw new Error("search failed");
    },
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  assert.deepEqual(shownIndexes(app), [0, 1, 2]);
  assert.deepEqual([0, 1, 2].map((index) => rankOf(app.rows[index])), [1, 2, 3]);
  assert.equal(app.rows[1].dataset.uri, undefined);
  const play = findElement(app.rows[1].tree, (node) => node.props?.className === "sa-play");
  assert.equal(play.props.children, "›");
  assert.equal(app.listNote.hidden, true);
  assert.ok(hasLog(app, "(shown 3, not on Spotify 0, failed lookups 1,"));
});

test("shows hosted rows unmatched when Spotify finds none of them", async () => {
  const app = loadSpotifyGapsExtension({ count: 25, missing: upTo(25, 0) });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"), 2000);

  assert.deepEqual(shownIndexes(app), upTo(20, 0));
  assert.equal(rankOf(app.rows[19]), 20);
  assert.equal(app.rows[0].dataset.uri, undefined);
  assert.equal(app.listNote.hidden, true);
});

test("shows hosted rows in rank order while later ones are found first", async () => {
  const gate = deferred();
  const app = loadSpotifyGapsExtension({
    count: 4,
    async beforeGraphqlRequest(_definition, variables) {
      if (variables?.searchTerm === "Song 0 Artist 0") await gate.promise;
    },
  });
  await app.run();
  await waitFor(() => searchedSongs(app).has("Song 3 Artist 3"));
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.deepEqual(shownIndexes(app), [], "nothing shows before the first row is settled");
  // Hosted rows have no language gate, so no lyrics language is looked up.
  assert.deepEqual(app.cosmosRequests.filter((url) => url.includes("/track/song")), []);

  gate.resolve();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.deepEqual(shownIndexes(app), [0, 1, 2, 3]);
  assert.deepEqual([0, 1, 2, 3].map((index) => rankOf(app.rows[index])), [1, 2, 3, 4]);
});

test("a slow Spotify lookup stops holding back the hosted rows below it", async () => {
  const gate = deferred();
  const app = loadSpotifyGapsExtension({
    count: 3,
    timerScale: 0.01,
    async beforeGraphqlRequest(_definition, variables) {
      if (variables?.searchTerm === "Song 0 Artist 0") await gate.promise;
    },
  });
  await app.run();
  await waitFor(() => shownIndexes(app).length === 3);
  assert.deepEqual([0, 1, 2].map((index) => rankOf(app.rows[index])), [1, 2, 3]);
  assert.equal(app.rows[0].dataset.uri, undefined, "shown unmatched while its lookup is slow");
  assert.equal(app.rows[1].dataset.uri, "spotify:track:song1");

  // The list settles without the slow lookup; the row gains its song later.
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  gate.resolve();
  await waitFor(() => app.rows[0].dataset.uri === "spotify:track:song0");
  assert.equal(rankOf(app.rows[0]), 1);
});

test("Best matches language switch requests and caches all-language results separately", async () => {
  const app = loadBestMatchesExtension({
    bestFetch: async (url) => {
      const langMode = new URL(url).searchParams.get("lang");
      return response(200, bestMatchesBody(bestFixture, {
        query: { ...bestSeedQuery, language: "en", language_mode: langMode, hidden: 2 },
      }));
    },
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.match(app.currentPage.innerHTML, /English · other languages left out/);
  const toggle = app.currentPage.querySelector(".sa-language-toggle");
  assert.ok(toggle);
  toggle.onclick();
  await waitFor(() => app.bestRequests.length === 2 &&
    app.currentPage.innerHTML.includes("Use same-language matches"));
  assert.equal(new URL(app.bestRequests[1]).searchParams.get("lang"), "all");
  assert.match(app.currentPage.innerHTML, /English · all languages/);
});

test("switching back to same-language Best matches reuses the saved list", async () => {
  const storage = new Map();
  const app = loadBestMatchesExtension({
    storage,
    bestFetch: async (url) => {
      const langMode = new URL(url).searchParams.get("lang");
      return response(200, bestMatchesBody(bestFixture, {
        query: { ...bestSeedQuery, language: "en", language_mode: langMode, hidden: 1 },
      }));
    },
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  const toggle = app.currentPage.querySelector(".sa-language-toggle");
  toggle.onclick();
  await waitFor(() => app.currentPage.innerHTML.includes("Use same-language matches"));
  assert.match(app.currentPage.innerHTML, /English · all languages/);
  toggle.onclick();
  await waitFor(() =>
    app.currentPage.innerHTML.includes('aria-pressed="false">Show all languages'));
  assert.match(app.currentPage.innerHTML, /English · other languages left out/);
  assert.deepEqual(
    app.bestRequests.map((url) => new URL(url).searchParams.get("lang")),
    ["same", "all"],
  );
  await waitFor(() => {
    const saved = JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}");
    return Boolean(
      saved.recommendations?.[bestCacheKey] &&
      saved.recommendations?.[bestCacheKey.replace(":same:", ":all:")],
    );
  }, 1000);
});

test("labels listener picks and keeps Audio only lists apart from them", async () => {
  const storage = new Map();
  const saved = () => JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}");
  const settled = () => app.logs.filter((line) => line.includes("Best matches metadata settled")).length;
  const app = loadBestMatchesExtension({
    storage,
    bestFetch: async (url) => {
      const audioOnly = new URL(url).searchParams.get("scene") === "0";
      return response(200, bestMatchesBody(audioOnly ? bestFixture : listenerBestFixture, {
        query: { ...bestSeedQuery, language: "en", language_mode: "same", hidden: 0 },
      }));
    },
  });
  await app.run();
  await waitFor(() => settled() === 1);
  let html = app.currentPage.innerHTML;
  assert.match(
    html,
    /<p class="sa-blurb">Likely covers, samples and shared melodies first, then similar-sounding songs by artists this song's listeners also play, marked Listeners also play\. Turn on Audio only to leave those out\.<\/p>/,
  );
  assert.match(
    html,
    /<button class="sa-audio-only" type="button" aria-pressed="false" title="Rank by audio alone, leaving out what this song's listeners also play">Audio only<\/button>/,
  );
  // Only an exact "listeners" basis is labelled; the label comes before the ranks.
  assert.match(
    html,
    /<span class="sa-why"> · <span class="sa-basis" title="Placed by what this song's listeners also play, not by audio alone">Listeners also play<\/span> · samples #2<\/span>/,
  );
  assert.match(html, /<span class="sa-why"> · melody #1 · samples #3<\/span>/);
  assert.equal(new URL(app.bestRequests[0]).searchParams.get("scene"), null);
  assert.equal(
    findElement(app.rows[0].tree, (node) => node.props?.className === "sa-basis"),
    null,
  );
  const why = findElement(app.rows[1].tree, (node) => node.props?.className === "sa-why");
  const basis = findElement(why, (node) => node.props?.className === "sa-basis");
  assert.equal(basis.props.title, "Placed by what this song's listeners also play, not by audio alone");
  assert.equal(basis.props.children, "Listeners also play");
  assert.equal(why.props.children.at(-1), " · samples #2");
  assert.equal(
    findElement(app.rows[1].tree, (node) => node.props?.className === "sa-row-content")
      .props["aria-label"],
    "Play Chanson Proche by Artiste Deux, placed by what this song's listeners also play rather than by audio alone",
  );
  await waitFor(() => Boolean(saved().recommendations?.[bestCacheKey]), 1000);
  assert.deepEqual(
    saved().recommendations[bestCacheKey].value.results.map((row) => row.basis),
    [undefined, "listeners"],
  );

  app.audioOnlyButton.onclick();
  assert.equal(storage.get("soundalike:audio-only:v1"), "true");
  assert.equal(app.activeElement, app.audioOnlyButton);
  await waitFor(() => settled() === 2);
  html = app.currentPage.innerHTML;
  const audioUrl = new URL(app.bestRequests[1]);
  assert.equal(audioUrl.searchParams.get("scene"), "0");
  assert.equal(audioUrl.searchParams.get("lang"), "same");
  assert.match(
    html,
    /<button class="sa-audio-only" type="button" aria-pressed="true" title="[^"]+">Audio only<\/button>/,
  );
  assert.match(
    html,
    /<p class="sa-blurb">Likely covers, samples and shared melodies first, then the songs that sound most alike\.<\/p>/,
  );
  // The tab keeps its name; the list itself carries no listener picks.
  assert.doesNotMatch(panelOf(html), /Listeners also play|class="sa-basis"/);
  assert.equal(
    findElement(app.rows[1].tree, (node) => node.props?.className === "sa-basis"),
    null,
  );
  await waitFor(
    () => Boolean(saved().recommendations?.[bestCacheKey.replace(":listeners:", ":audio:")]),
    1000,
  );

  // Back to listener-aware lists: the saved one shows without a new request.
  app.audioOnlyButton.onclick();
  assert.equal(storage.has("soundalike:audio-only:v1"), false);
  await waitFor(() => settled() === 3);
  assert.equal(app.bestRequests.length, 2);
  assert.match(app.currentPage.innerHTML, /aria-pressed="false" title="[^"]+">Audio only/);
  assert.match(app.currentPage.innerHTML, /class="sa-basis"/);
  assert.deepEqual(errorNotifications(app), []);
});

test("a saved Audio only choice applies to the next search", async () => {
  const storage = new Map([["soundalike:audio-only:v1", "true"]]);
  const app = loadBestMatchesExtension({ storage });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.equal(new URL(app.bestRequests[0]).searchParams.get("scene"), "0");
  assert.match(app.currentPage.innerHTML, /aria-pressed="true" title="[^"]+">Audio only/);
  await waitFor(() => {
    const cache = JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}");
    return Boolean(cache.recommendations?.[bestCacheKey.replace(":listeners:", ":audio:")]);
  }, 1000);
});

test("leaves Sounds like unfiltered and without the language switch", async () => {
  // Sounds like stands in when Best matches fail.
  const app = loadBestMatchesExtension({ bestFetch: async () => noPreview() });
  await app.run();
  await waitFor(() => app.feedback.panel.dataset.ready === "true");
  const html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-sounds"/);
  assert.match(html, /Dual-Sonic64/);
  assert.doesNotMatch(html, /<div class="sa-language-filter"/);
  assert.equal(app.currentPage.querySelector(".sa-language-toggle"), null);
  assert.equal(app.bestRequests.length, 1);
});

test("shows all languages without a switch when the seed language is unknown", async () => {
  const app = loadBestMatchesExtension({
    bestFetch: async () => response(200, bestMatchesBody(bestFixture, {
      query: { ...bestSeedQuery, language: "unknown", language_mode: "same", hidden: 0 },
    })),
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  const html = app.currentPage.innerHTML;
  assert.match(
    html,
    /<div class="sa-language-filter" role="status"><span>Language uncertain; showing all languages\.<\/span><span class="sa-filter-actions"><button class="sa-audio-only" type="button" aria-pressed="false" title="[^"]+">Audio only<\/button><\/span><\/div>/,
  );
  assert.equal(app.currentPage.querySelector(".sa-language-toggle"), null);
});

test("a main-only language guess labels Best matches and leaves Listeners also play uncertain", async () => {
  const app = loadBestMatchesExtension({
    bestFetch: async (url) => {
      const body = mainMatchesBody(new URL(url).searchParams.get("lang"));
      Object.assign(body.query, { language: "unknown", hidden: 0, main_language_guess: "en" });
      return response(200, body);
    },
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.match(app.currentPage.innerHTML, /<span>English \(best guess\) · other languages left out<\/span>/);
  assert.notEqual(app.currentPage.querySelector(".sa-language-toggle"), null);

  app.tab("listeners").onclick();
  await waitFor(() => hasLog(app, "Listeners also play metadata settled"));
  assert.match(app.currentPage.innerHTML, /<span>Language uncertain; showing all languages\.<\/span>/);
  assert.equal(app.currentPage.querySelector(".sa-language-toggle"), null);
});

test("ignores a main-only language guess that is not a language code", async () => {
  const app = loadBestMatchesExtension({
    bestFetch: async (url) => {
      const body = mainMatchesBody(new URL(url).searchParams.get("lang"));
      Object.assign(body.query, { language: "unknown", hidden: 0, main_language_guess: "<b>en</b>" });
      return response(200, body);
    },
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.match(app.currentPage.innerHTML, /<span>Language uncertain; showing all languages\.<\/span>/);
  assert.equal(app.currentPage.querySelector(".sa-language-toggle"), null);
});

test("switches result lists with tabs and arrow keys and keeps the choice", async () => {
  const app = loadBestMatchesExtension({ bestFetch: mainFetch });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  app.tab("listeners").onclick();
  await waitFor(() => hasLog(app, "Listeners also play metadata settled"));
  const html = app.currentPage.innerHTML;
  assert.match(html, /<div class="sa-kicker">LISTENERS ALSO PLAY · HOSTED LIBRARY<\/div>/);
  assert.match(html, /class="sa-panel sa-view-listeners"/);
  assert.match(html, /id="sa-tab-listeners"[^>]*aria-selected="true"/);
  assert.equal(app.rows[0].dataset.uri, "spotify:track:sounds0");
  assert.deepEqual(app.tabFocus, ["listeners"]);

  const handledKeys = [];
  const press = (tab, key) => {
    app.tab(tab).onkeydown({
      key,
      preventDefault() {
        handledKeys.push(key);
      },
    });
  };
  const view = () =>
    app.currentPage.innerHTML.match(/class="sa-panel sa-view-(\w+)"/)[1];
  press("listeners", "ArrowLeft");
  assert.equal(view(), "best");
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");
  press("best", "End");
  assert.equal(view(), "melody");
  press("melody", "Home");
  assert.equal(view(), "best");
  press("best", "ArrowRight");
  assert.equal(view(), "listeners");
  press("listeners", "ArrowRight");
  assert.equal(view(), "melody");
  // The ends wrap around.
  press("melody", "ArrowRight");
  assert.equal(view(), "best");
  press("best", "ArrowLeft");
  assert.equal(view(), "melody");
  press("melody", "a");
  assert.equal(view(), "melody");
  assert.deepEqual(
    handledKeys,
    ["ArrowLeft", "End", "Home", "ArrowRight", "ArrowRight", "ArrowRight", "ArrowLeft"],
  );
  assert.deepEqual(
    app.tabFocus,
    ["listeners", "best", "melody", "best", "listeners", "melody", "best", "melody"],
  );

  app.navigate("/album/elsewhere");
  assert.equal(app.currentPage, undefined);
  app.navigate("/soundalike");
  await waitFor(() => app.currentPage !== undefined);
  assert.equal(view(), "melody");
  assert.deepEqual(app.history, ["/soundalike", "/album/elsewhere", "/soundalike"]);
});

test("falls back to Sounds like when a song has no Deezer preview", async () => {
  const app = loadBestMatchesExtension({ bestFetch: async () => noPreview() });

  await app.run();
  await waitFor(() => app.feedback.panel.dataset.ready === "true");

  assert.equal(app.bestRequests.length, 1);
  assert.deepEqual(errorNotifications(app), []);
  let html = app.currentPage.innerHTML;
  assert.match(html, /<div class="sa-kicker">SOUNDS LIKE · HOSTED LIBRARY<\/div>/);
  assert.match(html, /class="sa-panel sa-view-sounds"/);
  assert.match(
    html,
    /<p class="sa-note">This song isn't on Deezer with a preview, so it has no best matches\. Showing Sounds like instead\.<\/p>/,
  );
  assert.equal(app.feedback.panel.hidden, false);

  app.tabs[0].onclick();
  html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-best"/);
  assert.match(
    html,
    /<div class="sa-state sa-state-error" role="alert">This song isn't on Deezer with a preview, so it has no best matches\.<\/div>/,
  );
  assert.doesNotMatch(html, /<div class="sa-row"/);

  app.tabs[1].onclick();
  assert.doesNotMatch(app.currentPage.innerHTML, /Showing Sounds like instead/);
});

test("reports both failures once without opening an empty page", async () => {
  const app = loadBestMatchesExtension({
    bestFetch: async () => noPreview(),
    soundsResponse: hostedMiss,
  });

  const page = await app.run();

  assert.equal(page, undefined);
  assert.deepEqual(app.history, []);
  const errors = errorNotifications(app);
  assert.equal(errors.length, 1);
  assert.match(errors[0][0], /not in the hosted library/);
  assert.match(errors[0][0], /isn't on Deezer with a preview/);
});

test("opens with Best matches still loading after a few seconds", async () => {
  const gate = deferred();
  const app = loadBestMatchesExtension({
    timerScale: 0.01,
    bestFetch: async () => {
      await gate.promise;
      return response(200, bestMatchesBody(bestFixture, {
        query: { ...bestSeedQuery, title: "Blinding Lights - Live" },
      }));
    },
  });

  await app.run();
  let html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-best"/);
  assert.match(
    html,
    /<div class="sa-state" role="status">Listening for best matches… songs outside the library take a few seconds\.<\/div>/,
  );
  assert.equal(app.rows[0].tree, undefined);

  gate.resolve();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  html = app.currentPage.innerHTML;
  assert.match(html, /<span class="sa-tag">Melody \+ samples<\/span>/);
  assert.match(html, /Matched to “Blinding Lights - Live” by The Weeknd\./);
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");
});

test("switches to Sounds like when slow Best matches fail", async () => {
  const gate = deferred();
  const app = loadBestMatchesExtension({
    timerScale: 0.01,
    bestFetch: async () => {
      await gate.promise;
      return noPreview();
    },
  });

  await app.run();
  assert.match(app.currentPage.innerHTML, /class="sa-panel sa-view-best"/);
  gate.resolve();
  await waitFor(() => app.feedback.panel.dataset.ready === "true");

  const html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-sounds"/);
  assert.match(html, /no best matches\. Showing Sounds like instead\./);
  assert.equal(app.feedback.panel.hidden, false);
});

test("keeps a chosen list when Best matches fail later", async () => {
  const gate = deferred();
  const app = loadBestMatchesExtension({
    timerScale: 0.01,
    bestFetch: async () => {
      await gate.promise;
      return noPreview();
    },
  });

  await app.run();
  app.tabs[0].onclick();
  assert.deepEqual(app.tabFocus, ["best"]);
  gate.resolve();
  await waitFor(() => /role="alert"/.test(app.currentPage.innerHTML));

  const html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-best"/);
  assert.match(html, /isn't on Deezer with a preview/);
  assert.doesNotMatch(html, /Showing Sounds like instead/);
});

test("retries a busy matcher before falling back to Sounds like", async () => {
  let calls = 0;
  const recovered = loadBestMatchesExtension({
    timerScale: 0.01,
    bestFetch: async () => (++calls === 1
      ? response(503, { ok: false, error: "busy" })
      : response(200, bestMatchesBody(bestFixture, { cached: true }))),
  });
  await recovered.run();
  await waitFor(() => hasLog(recovered, "Best matches metadata settled"));
  assert.equal(recovered.bestRequests.length, 2);
  let html = recovered.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-best"/);
  assert.match(html, /<span class="sa-tag">In our library<\/span>/);
  assert.doesNotMatch(html, /Matched in/);

  const busy = loadBestMatchesExtension({
    timerScale: 0.01,
    bestFetch: async () => response(503, { ok: false, error: "busy" }),
  });
  await busy.run();
  await waitFor(() =>
    /Showing Sounds like instead/.test(busy.currentPage?.innerHTML || ""));
  assert.equal(busy.bestRequests.length, 3);
  html = busy.currentPage.innerHTML;
  assert.match(
    html,
    /The matcher is busy right now\. Try again in a moment\. Showing Sounds like instead\./,
  );
});

test("restores cached Best matches without asking the matcher again", async () => {
  const storage = new Map();
  const first = loadBestMatchesExtension({
    storage,
    bestFetch: async () => response(200, bestMatchesBody(bestFixture, {
      query: { ...bestSeedQuery, source: "live" },
    })),
  });
  await first.run();
  await waitFor(() => hasLog(first, "Best matches metadata settled"));
  let html = first.currentPage.innerHTML;
  assert.match(html, /<span class="sa-tag">Heard live just now<\/span>/);
  assert.match(html, /<span class="sa-tag">Matched in 2\.3 s<\/span>/);

  const saved = () => {
    const raw = storage.get("soundalike:spicetify-cache:v9");
    return raw ? JSON.parse(raw) : null;
  };
  await waitFor(() =>
    Boolean(
      saved()?.recommendations?.[bestCacheKey] &&
      saved().spotifyTracks?.["result:chanson proche::artiste deux"],
    ), 1000);
  assert.ok(storage.get("soundalike:spicetify-cache:v9").length < 10000);
  const entry = saved().recommendations[bestCacheKey].value;
  assert.deepEqual(
    Object.keys(entry).sort(),
    ["listeners", "main", "query", "results", "serverCached", "totalMs"],
  );
  assert.deepEqual(
    entry.query,
    { id: 908604612, title: "Blinding Lights", artist: "The Weeknd", source: "live",
      language: "unknown", languageMode: "same", bpm: null },
  );
  // A server without the main list: Best matches stand in for it.
  assert.deepEqual(entry.main, []);
  assert.deepEqual(entry.listeners, []);
  assert.equal(entry.results.length, 2);
  assert.deepEqual(entry.results[0], {
    title: "Save Your Tears",
    artist: "The Weeknd",
    matchNote: "melody #1 · samples #3",
  });

  const second = loadBestMatchesExtension({
    storage,
    bestFetch: async () => response(500, { ok: false }),
  });
  await second.run();
  await waitFor(() => hasLog(second, "Best matches metadata settled"));

  assert.deepEqual(second.bestRequests, []);
  assert.deepEqual(second.urls.filter((url) => !url.endsWith("/health")), []);
  assert.deepEqual(second.graphqlRequests, []);
  assert.deepEqual(second.cosmosRequests, []);
  html = second.currentPage.innerHTML;
  assert.match(html, /<span class="sa-tag">Heard live earlier<\/span>/);
  assert.doesNotMatch(html, /Matched in/);
  assert.equal(second.rows[1].dataset.uri, "spotify:track:best1");
});

test("ignores an older search that finishes after a newer one opened", async () => {
  const soundsGate = deferred();
  const bestGate = deferred();
  const app = loadBestMatchesExtension({
    seedTrack: {
      name: "Song A",
      firstArtist: { items: [{ profile: { name: "Artist A" } }] },
    },
    languageByTrackId: {
      test: "en",
      other: "en",
      best0: "en",
      best1: "fr",
      sounds0: "en",
    },
    soundsResponse: async (url) => {
      if (url.includes("Song+A")) await soundsGate.promise;
      return response(200, { ...recommendation, results: soundsFixture });
    },
    bestFetch: async (url) => {
      if (url.includes("title=Song+A")) await bestGate.promise;
      return response(200, bestMatchesBody());
    },
  });

  const older = app.run("spotify:track:test");
  await waitFor(() => app.bestRequests.some((url) => url.includes("title=Song+A")));
  await app.run("spotify:track:other");
  const page = app.currentPage;
  assert.match(page.innerHTML, /<div class="sa-seed-title">Blinding Lights<\/div>/);
  assert.deepEqual(app.history, ["/soundalike"]);

  soundsGate.resolve();
  bestGate.resolve();
  await older;
  await new Promise((resolve) => setTimeout(resolve, 20));

  assert.deepEqual(app.history, ["/soundalike"]);
  assert.equal(app.currentPage, page);
  assert.doesNotMatch(app.currentPage.innerHTML, /Song A/);
  assert.deepEqual(errorNotifications(app), []);
});

test("keeps a dismissed survey closed when switching lists", async () => {
  const app = loadBestMatchesExtension({ bestFetch: async () => noPreview() });
  await app.run();
  await waitFor(() => app.feedback.panel.dataset.ready === "true");
  assert.equal(app.feedback.panel.hidden, false);

  app.feedback.dismiss.onclick();
  assert.equal(app.feedback.panel.hidden, true);
  // The harness reuses one panel; a real re-render creates a fresh one.
  app.feedback.panel.dataset = {};
  const settledCount = () =>
    app.logs.filter((line) => line.includes("Spotify metadata settled")).length;
  const before = settledCount();
  app.tabs[0].onclick();
  app.tabs[1].onclick();
  await waitFor(() => settledCount() > before);

  assert.equal(app.feedback.panel.dataset.ready, undefined);
  assert.equal(app.feedback.panel.hidden, true);
});

const localMiss = async () => response(200, {
  ok: false,
  error: "The local engine couldn't analyze this song.",
});

test("asks before sending a local companion search to Best matches", async () => {
  const app = loadBestMatchesExtension({ localCompanion: true });
  await app.run();
  await waitFor(() => app.feedback.panel.dataset.ready === "true");

  assert.deepEqual(app.bestRequests, []);
  assert.deepEqual(
    app.urls.filter((url) => !url.endsWith("/health")),
    ["http://127.0.0.1:8787/api/recommend"],
  );
  let html = app.currentPage.innerHTML;
  assert.match(html, /<div class="sa-kicker">SOUNDS LIKE · LOCAL ENGINE<\/div>/);
  assert.match(html, /id="sa-tab-sounds"[^>]*aria-selected="true"/);
  assert.doesNotMatch(html, /<p class="sa-note">/);

  app.tabs[0].onclick();
  html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-best"/);
  assert.match(html, /Your local companion keeps searches on this computer\./);
  assert.match(
    html,
    /<button class="sa-best-offer" type="button">Get best matches<\/button>/,
  );
  assert.deepEqual(app.bestRequests, []);

  app.offerButton.onclick();
  assert.match(app.currentPage.innerHTML, /Listening for best matches/);
  assert.deepEqual(app.tabFocus, ["best", "best"]);
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  assert.equal(app.bestRequests.length, 1);
  const bestUrl = new URL(app.bestRequests[0]);
  assert.equal(bestUrl.searchParams.get("title"), "Blinding Lights");
  assert.equal(bestUrl.searchParams.get("artist"), "The Weeknd");
  html = app.currentPage.innerHTML;
  assert.doesNotMatch(html, /<button class="sa-best-offer"/);
  assert.match(html, /<span class="sa-why"> · melody #1 · samples #3<\/span>/);
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");
  assert.deepEqual(errorNotifications(app), []);
});

test("keeps the Best matches tab open when an offered search fails", async () => {
  const app = loadBestMatchesExtension({
    localCompanion: true,
    bestFetch: async () => noPreview(),
  });
  await app.run();
  await waitFor(() => app.feedback.panel.dataset.ready === "true");

  app.tabs[0].onclick();
  app.offerButton.onclick();
  await waitFor(() => /role="alert"/.test(app.currentPage.innerHTML));

  const html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-best"/);
  assert.match(html, /This song isn't on Deezer with a preview/);
  assert.equal(app.bestRequests.length, 1);
  assert.deepEqual(errorNotifications(app), []);
});

test("shows saved Best matches to a local companion without asking", async () => {
  const storage = new Map();
  const first = loadBestMatchesExtension({ storage });
  await first.run();
  await waitFor(() => hasLog(first, "Best matches metadata settled"));
  await waitFor(() =>
    Boolean(
      JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}")
        .recommendations?.[bestCacheKey],
    ), 1000);

  const second = loadBestMatchesExtension({ storage, localCompanion: true });
  await second.run();
  await waitFor(() => second.feedback.panel.dataset.ready === "true");
  second.tabs[0].onclick();
  await waitFor(() => hasLog(second, "Best matches metadata settled"));

  assert.deepEqual(second.bestRequests, []);
  const html = second.currentPage.innerHTML;
  assert.doesNotMatch(html, /<button class="sa-best-offer"/);
  assert.match(html, /<span class="sa-tag">In our library<\/span>/);
  assert.equal(second.rows[0].dataset.uri, "spotify:track:best0");
});

test("offers Best matches when the local companion finds no Sounds like list", async () => {
  const app = loadBestMatchesExtension({
    localCompanion: true,
    soundsResponse: localMiss,
  });
  const page = await app.run();

  assert.notEqual(page, undefined);
  assert.deepEqual(app.bestRequests, []);
  assert.deepEqual(errorNotifications(app), []);
  assert.match(page.innerHTML, /class="sa-panel sa-view-best"/);
  assert.match(
    page.innerHTML,
    /<p class="sa-note">The local engine couldn't analyze this song\.<\/p>/,
  );
  assert.match(
    page.innerHTML,
    /<button class="sa-best-offer" type="button">Get best matches<\/button>/,
  );

  app.offerButton.onclick();
  assert.deepEqual(app.tabFocus, ["best"]);
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.equal(app.bestRequests.length, 1);
  assert.doesNotMatch(app.currentPage.innerHTML, /<p class="sa-note">/);
  assert.equal(app.activeElement, app.tabs[0]);
});

test("keeps keyboard focus on the tabs while a list arrives", async () => {
  const app = loadBestMatchesExtension({ localCompanion: true });
  await app.run();
  await waitFor(() => app.feedback.panel.dataset.ready === "true");

  app.tabs[0].onclick();
  app.focusOn(app.offerButton);
  app.offerButton.onclick();
  assert.equal(app.activeElement, app.tabs[0]);
  assert.deepEqual(app.tabFocus, ["best", "best"]);

  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");
  assert.equal(app.activeElement, app.tabs[0]);
  assert.deepEqual(app.tabFocus, ["best", "best", "best"]);
});

test("leaves focus outside the page alone when a list arrives", async () => {
  const gate = deferred();
  const app = loadBestMatchesExtension({
    timerScale: 0.01,
    bestFetch: async () => {
      await gate.promise;
      return response(200, bestMatchesBody());
    },
  });
  await app.run();
  assert.match(app.currentPage.innerHTML, /Listening for best matches/);

  const searchBox = { id: "spotify-search" };
  app.focusOn(searchBox);
  gate.resolve();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");
  assert.equal(app.activeElement, searchBox);
  assert.deepEqual(app.tabFocus, []);
});

test("shows the main list in Best matches and Listeners also play one tab away", async () => {
  const app = loadBestMatchesExtension({ bestFetch: mainFetch });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  let html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-best"/);
  assert.match(
    html,
    /id="sa-tab-best"[^>]*aria-selected="true" tabindex="0">Best matches<\/button><button [^>]*id="sa-tab-listeners"[^>]*aria-selected="false" tabindex="-1">Listeners also play<\/button><button [^>]*id="sa-tab-melody"[^>]*aria-selected="false" tabindex="-1">Melody match<\/button><\/div>/,
  );
  assert.match(
    html,
    /<p class="sa-blurb">Likely covers, samples and shared melodies first, then the songs that sound most alike, nudged toward artists this song's listeners also play\. Turn on Audio only to rank by sound alone\.<\/p>/,
  );
  assert.match(
    html,
    /<span class="sa-tag">Melody, samples \+ sound<\/span><span class="sa-tag">In our library<\/span><span class="sa-tag">Matched in 2\.3 s<\/span>/,
  );
  // The server's hidden count (2 here) is for its fused order of every channel,
  // not for the main list, so it is not shown.
  assert.match(html, /English · other languages left out/);
  assert.doesNotMatch(html, /other-language match/);
  // The audio head's rows say which channels placed them; the sound order's
  // rows say nothing, and no row is labelled a listener pick.
  assert.match(html, /<span class="sa-why"> · melody #1 · samples #3<\/span>/);
  assert.equal((html.match(/class="sa-why"/g) || []).length, 1);
  assert.doesNotMatch(html, /class="sa-basis"|Vibe Only|Sounds Only/);
  assert.match(html, /class="sa-list-head sa-with-stems"/);
  assert.equal((html.match(/<div class="sa-row"/g) || []).length, 2);
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");
  assert.equal(app.rows[1].dataset.uri, "spotify:track:best1");
  assert.equal(app.rows[1].hidden, false);

  app.tab("listeners").onclick();
  await waitFor(() => hasLog(app, "Listeners also play metadata settled"));
  html = app.currentPage.innerHTML;
  assert.match(html, /<div class="sa-kicker">LISTENERS ALSO PLAY · HOSTED LIBRARY<\/div>/);
  assert.match(
    html,
    /class="sa-panel sa-view-listeners" id="sa-panel" role="tabpanel" aria-labelledby="sa-tab-listeners"/,
  );
  assert.match(html, /id="sa-tab-listeners"[^>]*aria-selected="true" tabindex="0"/);
  assert.match(
    html,
    /<p class="sa-blurb">Songs by other artists that this song's listeners also play, one per artist\. The likelier its listeners are to play a song, and the closer it sounds, the higher it ranks\.<\/p>/,
  );
  assert.match(
    html,
    /<span class="sa-tag">What listeners play<\/span><span class="sa-tag">In our library<\/span><span class="sa-tag">Matched in 2\.3 s<\/span>/,
  );
  assert.match(
    html,
    /<div class="sa-language-filter" role="status"><span>English · other languages left out<\/span><span class="sa-filter-actions"><button class="sa-language-toggle" type="button" aria-pressed="false">Show all languages<\/button><button class="sa-audio-only" type="button" aria-pressed="false" title="[^"]+">Audio only<\/button><\/span><\/div>/,
  );
  assert.doesNotMatch(html, /other-language match/);
  // Every row here is a listener pick, so none is labelled as one.
  assert.doesNotMatch(html, /class="sa-why"|class="sa-basis"/);
  assert.doesNotMatch(html, /<div class="sa-bpm">BPM<\/div>/);
  assert.doesNotMatch(html, /<section class="sa-feedback"/);
  assert.equal((html.match(/<div class="sa-row"/g) || []).length, 2);
  assert.equal(app.rows[0].dataset.uri, "spotify:track:sounds0");
  assert.equal(app.rows[1].dataset.uri, "spotify:track:best1");
  // The server filtered languages; Spotify's lyrics gate would hide the French row.
  assert.equal(app.rows[1].hidden, false);
  for (const className of ["sa-why", "sa-bpm", "sa-basis"]) {
    assert.equal(
      findElement(app.rows[1].tree, (node) => node.props?.className === className),
      null,
    );
  }
  assert.equal(
    findElement(app.rows[1].tree, (node) => node.props?.className === "sa-row-content")
      .props["aria-label"],
    "Play Chanson Proche by Artiste Deux",
  );
  // Both lists come from one any-song request.
  assert.equal(app.bestRequests.length, 1);
  assert.deepEqual(app.urls.filter((url) => !url.endsWith("/health")), []);
  assert.deepEqual(app.tabFocus, ["listeners"]);
  assert.equal(app.feedback.panel.dataset.ready, undefined);
  assert.deepEqual(errorNotifications(app), []);
});

test("Listeners also play shares the Best matches language switch", async () => {
  const app = loadBestMatchesExtension({ bestFetch: mainFetch });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  app.tab("listeners").onclick();
  app.currentPage.querySelector(".sa-language-toggle").onclick();
  assert.match(app.currentPage.innerHTML, /class="sa-panel sa-view-listeners"/);
  assert.match(
    app.currentPage.innerHTML,
    /<div class="sa-state" role="status">Finding songs this song's listeners also play…<\/div>/,
  );

  await waitFor(() => app.currentPage.innerHTML.includes("English · all languages"));
  let html = app.currentPage.innerHTML;
  assert.equal(new URL(app.bestRequests[1]).searchParams.get("lang"), "all");
  assert.match(html, /class="sa-panel sa-view-listeners"/);
  assert.match(html, /aria-pressed="true">Use same-language matches<\/button>/);
  assert.equal(app.tabFocus.at(-1), "listeners");

  app.tab("best").onclick();
  html = app.currentPage.innerHTML;
  assert.match(html, /English · all languages/);
  assert.match(html, /aria-pressed="true">Use same-language matches<\/button>/);

  app.tab("listeners").onclick();
  app.currentPage.querySelector(".sa-language-toggle").onclick();
  await waitFor(() =>
    app.currentPage.innerHTML.includes("English · other languages left out"));
  assert.deepEqual(
    app.bestRequests.map((url) => new URL(url).searchParams.get("lang")),
    ["same", "all"],
  );
});

test("explains an empty Listeners also play when the artist has no listener data", async () => {
  const app = loadBestMatchesExtension({
    bestFetch: async (url) => {
      const body = withoutListeners(mainMatchesBody(new URL(url).searchParams.get("lang")));
      body.query.scene = "unknown_artist";
      return response(200, body);
    },
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");
  // Without listener data the main list is in sound order, so Best matches
  // doesn't claim a listener nudge.
  assert.match(
    app.currentPage.innerHTML,
    /<p class="sa-blurb">Likely covers, samples and shared melodies first, then the songs that sound most alike\.<\/p>/,
  );

  app.tab("listeners").onclick();
  const html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-listeners"/);
  // An empty list has no ranking to describe, so only its note shows.
  assert.doesNotMatch(html, /class="sa-blurb"/);
  assert.match(
    html,
    /<div class="sa-state" role="status">We don't know what this artist's listeners play yet, so there's no list here\. Best matches still has this song's closest matches\.<\/div>/,
  );
  assert.match(html, /<button class="sa-audio-only" type="button" aria-pressed="false"/);
  assert.doesNotMatch(html, /<div class="sa-row"|class="sa-language-filter"/);
  assert.equal(app.bestRequests.length, 1);
});

test("describes Best matches the five-signal model ranked, with or without listener data", async () => {
  // After the audio head the server's rows come from the model (basis "consensus").
  const consensusBody = (url, scene) => {
    const body = mainMatchesBody(new URL(url).searchParams.get("lang"), {
      main: mainFixture.map((item, index) => ({
        ...item,
        ...(item.basis === "sound" ? { basis: "consensus", ranks_all: { sound: 3, head: 37 } } : {}),
        match: [97, 82, 60][index],
        overall: [97, 82, 60][index],
      })),
    });
    body.query.scene = scene;
    return scene === "on" ? body : withoutListeners(body);
  };
  const storage = new Map();
  for (const scene of ["on", "unknown_artist"]) {
    const app = loadBestMatchesExtension({
      storage: scene === "on" ? storage : new Map(),
      bestFetch: async (url) => response(200, consensusBody(url, scene)),
    });
    await app.run();
    await waitFor(() => hasLog(app, "Best matches metadata settled"));

    const html = app.currentPage.innerHTML;
    assert.match(
      html,
      /<p class="sa-blurb">Likely covers, samples and shared melodies first, then other artists' songs a model ranks closest, from five signals: sound, scene, playlists, melody and samples\. Turn on Audio only to rank by sound alone\.<\/p>/,
    );
    assert.match(html, /<span class="sa-tag">Five signals<\/span>/);
    // Only the audio head's rows say which channels placed them; no row is labelled.
    assert.equal((html.match(/class="sa-why"/g) || []).length, 1);
    assert.doesNotMatch(html, /class="sa-basis"/);
    const matchOf = (row) => findElement(row.tree, (node) => node.props?.className === "sa-match");
    assert.equal(
      matchOf(app.rows[0]).props["aria-label"],
      "Match 97%: how strongly Soundalike ranks it for this song. " +
        "Sound match 97%: sounds more alike than 97% of typical matches",
    );
    // A consensus row's match scores the model's ranking, not its sound.
    assert.equal(
      matchOf(app.rows[1]).props["aria-label"],
      "Match 82%: how strongly Soundalike ranks it for this song",
    );
    assert.equal(
      findElement(matchOf(app.rows[1]), (node) => node.type === "i").props.style.width,
      "82%",
    );
    assert.deepEqual(errorNotifications(app), []);
  }
  await waitFor(() => Boolean(
    JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}").recommendations?.[bestCacheKey],
  ), 1000);
  assert.deepEqual(
    JSON.parse(storage.get("soundalike:spicetify-cache:v9"))
      .recommendations[bestCacheKey].value.main.map((row) => row.basis),
    ["audio", "consensus"],
  );
});

test("shows Listeners also play loading until slow Best matches arrive", async () => {
  const gate = deferred();
  const app = loadBestMatchesExtension({
    timerScale: 0.01,
    bestFetch: async (url) => {
      await gate.promise;
      return mainFetch(url);
    },
  });
  await app.run();
  assert.match(app.currentPage.innerHTML, /Listening for best matches/);
  assert.match(app.currentPage.innerHTML, /id="sa-tab-listeners"[^>]*aria-selected="false"/);
  app.tab("listeners").onclick();
  assert.match(
    app.currentPage.innerHTML,
    /<div class="sa-state" role="status">Finding songs this song's listeners also play…<\/div>/,
  );

  gate.resolve();
  await waitFor(() => hasLog(app, "Listeners also play metadata settled"));
  assert.match(app.currentPage.innerHTML, /class="sa-panel sa-view-listeners"/);
  assert.equal(app.rows[0].dataset.uri, "spotify:track:sounds0");
});

test("Audio only empties Listeners also play with a note", async () => {
  const storage = new Map([["soundalike:audio-only:v1", "true"]]);
  const app = loadBestMatchesExtension({
    storage,
    bestFetch: async (url) => {
      const params = new URL(url).searchParams;
      const body = mainMatchesBody(params.get("lang"));
      return response(200, params.get("scene") === "0" ? withoutListeners(body) : body);
    },
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.equal(new URL(app.bestRequests[0]).searchParams.get("scene"), "0");
  let html = app.currentPage.innerHTML;
  assert.match(
    html,
    /<p class="sa-blurb">Likely covers, samples and shared melodies first, then the songs that sound most alike\.<\/p>/,
  );

  app.tab("listeners").onclick();
  html = app.currentPage.innerHTML;
  assert.doesNotMatch(html, /class="sa-blurb"/);
  assert.match(
    html,
    /<div class="sa-state" role="status">Audio only is on, and this list comes from what this song's listeners also play\. Turn Audio only off to see it\.<\/div>/,
  );
  assert.match(html, /aria-pressed="true" title="[^"]+">Audio only<\/button>/);
  assert.doesNotMatch(html, /<div class="sa-row"/);

  app.audioOnlyButton.onclick();
  assert.equal(storage.has("soundalike:audio-only:v1"), false);
  await waitFor(() => app.logs.some((line) =>
    line.includes("Listeners also play metadata settled") && line.includes("(shown 2,")));
  html = app.currentPage.innerHTML;
  assert.equal(new URL(app.bestRequests[1]).searchParams.get("scene"), null);
  assert.match(html, /class="sa-panel sa-view-listeners"/);
  assert.match(html, /<p class="sa-blurb">Songs by other artists that this song's listeners also play/);
  assert.match(html, /aria-pressed="false" title="[^"]+">Audio only<\/button>/);
  assert.equal(app.rows[0].dataset.uri, "spotify:track:sounds0");
});

test("offers Listeners also play to local companion searches", async () => {
  const app = loadBestMatchesExtension({ localCompanion: true, bestFetch: mainFetch });
  await app.run();
  await waitFor(() => app.feedback.panel.dataset.ready === "true");
  let html = app.currentPage.innerHTML;
  assert.match(
    html,
    />Best matches<\/button><button [^>]*id="sa-tab-listeners"[^>]*>Listeners also play<\/button><button [^>]*id="sa-tab-melody"[^>]*>Melody match<\/button><button [^>]*id="sa-tab-sounds"[^>]*>Sounds like<\/button>/,
  );
  assert.equal(app.bestRequests.length, 0);

  app.tab("listeners").onclick();
  html = app.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-listeners"/);
  assert.match(html, /<button class="sa-best-offer" type="button">Get best matches<\/button>/);
  assert.equal(app.bestRequests.length, 0);

  app.offerButton.onclick();
  await waitFor(() => hasLog(app, "Listeners also play metadata settled"));
  assert.equal(app.bestRequests.length, 1);
  assert.match(app.currentPage.innerHTML, /class="sa-panel sa-view-listeners"/);
  assert.equal(app.rows[0].dataset.uri, "spotify:track:sounds0");
});

test("restores a saved Listeners also play list without asking the matcher again", async () => {
  const storage = new Map();
  const first = loadBestMatchesExtension({ storage, bestFetch: mainFetch });
  await first.run();
  await waitFor(() => hasLog(first, "Best matches metadata settled"));
  first.tab("listeners").onclick();
  await waitFor(() => hasLog(first, "Listeners also play metadata settled"));
  const saved = () =>
    JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}");
  await waitFor(() => Boolean(
    saved().recommendations?.[bestCacheKey] &&
    saved().spotifyTracks?.["result:save your tears::the weeknd"] &&
    saved().spotifyTracks?.["result:take my breath::the weeknd"] &&
    saved().spotifyTracks?.["result:chanson proche::artiste deux"],
  ), 1000);
  const entry = saved().recommendations[bestCacheKey].value;
  assert.deepEqual(entry.listeners, [
    { id: 41, title: "Take My Breath", artist: "The Weeknd" },
    { id: 42, title: "Chanson Proche", artist: "Artiste Deux" },
  ]);
  // Only the audio head's rows keep the channel ranks that placed them.
  assert.deepEqual(entry.main, [
    { id: 31, title: "Save Your Tears", artist: "The Weeknd",
      matchNote: "melody #1 · samples #3", basis: "audio" },
    { id: 32, title: "Chanson Proche", artist: "Artiste Deux", matchNote: "", basis: "sound" },
  ]);
  assert.equal(entry.vibe, undefined);
  assert.equal(entry.sounds, undefined);

  const second = loadBestMatchesExtension({
    storage,
    bestFetch: async () => response(500, { ok: false }),
  });
  // The tab chosen last is where the next search opens.
  await second.run();
  await waitFor(() => hasLog(second, "Listeners also play metadata settled"));
  assert.ok(!hasLog(second, "Best matches metadata settled"));

  assert.deepEqual(second.bestRequests, []);
  assert.deepEqual(second.urls.filter((url) => !url.endsWith("/health")), []);
  assert.deepEqual(second.graphqlRequests, []);
  const html = second.currentPage.innerHTML;
  assert.match(html, /class="sa-panel sa-view-listeners"/);
  assert.match(
    html,
    /<span class="sa-tag">What listeners play<\/span><span class="sa-tag">In our library<\/span><\/div>/,
  );
  assert.doesNotMatch(html, /Matched in/);
  assert.equal(second.rows[0].dataset.uri, "spotify:track:sounds0");
  assert.equal(second.rows[1].dataset.uri, "spotify:track:best1");
});

// A server that can match a part of the preview says so in every answer
// (query.parts) and names the part an answer is for (query.part).
const PARTS_INFO = { min_s: 10, max_s: 30, preview_s: 30, song_offset_s: 48 };

function partsFetch({ parts = PARTS_INFO, refuse = false } = {}) {
  return async (url) => {
    const params = new URL(url).searchParams;
    const part = params.get("part");
    if (part && refuse) return response(404, { ok: false, error: "choosing a part of the preview is not enabled" });
    const body = mainMatchesBody(params.get("lang"));
    if (parts) body.query.parts = parts;
    if (part && parts) {
      const [start, end] = part.split("-").map(Number);
      body.query.part = { start, end, heard: { sonic: [10, 30], samples: [15.31, 30.63], melody: [10, 30] } };
      body.results.main = [...body.results.main].reverse();
    }
    return response(200, body);
  };
}

async function openPartsPage(options = {}) {
  const app = loadBestMatchesExtension({ bestFetch: partsFetch(options.fetch), ...options });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  return app;
}

const partParams = (app) => app.bestRequests.map((url) => new URL(url).searchParams.get("part"));

test("Match a part stays hidden with a server that cannot match parts", async () => {
  const app = await openPartsPage({ fetch: { parts: null } });
  assert.doesNotMatch(app.currentPage.innerHTML, /class="sa-part-open"|class="sa-part-chip"|class="sa-part"/);
  assert.equal(app.currentPage.querySelector(".sa-part-open"), null);
  assert.deepEqual(partParams(app), [null]);
});

test("Match a part opens a picker in the header, and Apply reloads the hosted lists for the span", async () => {
  const storage = new Map();
  const app = await openPartsPage({ storage });
  let html = app.currentPage.innerHTML;
  assert.match(
    html,
    /<button class="sa-part-open" type="button" aria-expanded="false" aria-controls="sa-part">Match a part <span class="sa-beta">beta<\/span><\/button>/,
  );
  // The button sits in the header, after the seed's play button.
  assert.ok(html.indexOf('class="sa-seed-play"') < html.indexOf('class="sa-part-open"'));
  assert.ok(html.indexOf('class="sa-part-open"') < html.indexOf('class="sa-tabs"'));
  assert.doesNotMatch(html, /class="sa-part"|class="sa-part-chip"/);

  app.partControls.open.onclick();
  html = app.currentPage.innerHTML;
  assert.match(html, /aria-expanded="true" aria-controls="sa-part"/);
  assert.match(
    html,
    /<span class="sa-beta">New · beta<\/span> Soundalike hears a 30-second preview\. Pick the part of it you care about\.<\/p>/,
  );
  assert.match(
    html,
    /<div class="sa-part-span" role="slider" tabindex="0" aria-label="Part of the preview to match" aria-valuemin="0" aria-valuemax="20" aria-valuenow="10" aria-valuetext="0:58–1:08 of the song · 10 s"/,
  );
  assert.match(html, /<span>0:48<\/span><span>0:58<\/span><span>1:08<\/span><span>1:18<\/span>/);
  assert.match(html, /<p class="sa-part-label">0:58–1:08 of the song · 10 s<\/p>/);
  assert.match(html, /Sounds like always uses the whole song/);
  assert.match(html, /in a few songs it is elsewhere/);
  assert.deepEqual(app.partLengths.map((button) => button.dataset.length), ["10", "15", "20"]);
  // The keyboard lands on the span.
  assert.equal(app.activeElement, app.partControls.span);

  // Arrow keys move the span in 5-second steps; Shift changes its length.
  const key = (name, shiftKey = false) => app.partControls.span.onkeydown({ key: name, shiftKey });
  key("ArrowRight");
  assert.equal(app.partControls.label.textContent, "1:03–1:13 of the song · 10 s");
  assert.equal(app.partControls.span.attributes["aria-valuenow"], "15");
  assert.equal(app.partControls.span.style.left, "50%");
  key("ArrowRight", true);
  assert.equal(app.partControls.label.textContent, "1:03–1:18 of the song · 15 s");
  // At the end of the preview a longer part grows backwards, up to 20 s.
  key("ArrowRight", true);
  key("ArrowRight", true);
  assert.equal(app.partControls.label.textContent, "0:58–1:18 of the song · 20 s");
  key("Home");
  assert.equal(app.partControls.label.textContent, "0:48–1:08 of the song · 20 s");
  // A length button keeps the start.
  app.partLengths[1].onclick();
  assert.equal(app.partControls.label.textContent, "0:48–1:03 of the song · 15 s");
  // Dragging the span moves it: 300 px are the 30 seconds.
  app.partControls.track.onpointerdown({ clientX: 50, pointerId: 1, target: {} });
  app.partControls.track.onpointermove({ clientX: 152 });
  app.partControls.track.onpointerup({});
  assert.equal(app.partControls.label.textContent, "0:58–1:13 of the song · 15 s");
  // Dragging the end edge resizes it, never under 10 s.
  app.partControls.track.onpointerdown({ clientX: 250, pointerId: 1, target: { dataset: { edge: "end" } } });
  app.partControls.track.onpointermove({ clientX: 120 });
  app.partControls.track.onpointerup({});
  assert.equal(app.partControls.label.textContent, "0:58–1:08 of the song · 10 s");
  key("End");
  assert.equal(app.partControls.label.textContent, "1:08–1:18 of the song · 10 s");
  assert.deepEqual(partParams(app), [null]);

  app.partControls.apply.onclick();
  await waitFor(() => app.bestRequests.length === 2 &&
    app.rows[0].dataset.uri === "spotify:track:best1");
  assert.deepEqual(partParams(app), [null, "20-30"]);
  html = app.currentPage.innerHTML;
  assert.match(
    html,
    /<div class="sa-part-chip" role="status"><span>Matching 1:08–1:18 of the song<\/span> · <button class="sa-part-clear" type="button" title="Match the whole preview again">whole preview<\/button><\/div>/,
  );
  assert.doesNotMatch(html, /class="sa-part"/);
  // Listeners also play and Melody match read the same answer, so they follow.
  app.tab("listeners").onclick();
  assert.match(app.currentPage.innerHTML, /class="sa-part-chip"/);
  assert.equal(app.bestRequests.length, 2);
  // Each part's list is saved apart from the whole preview's.
  await waitFor(() => Boolean(
    JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}")
      .recommendations?.[`${bestCacheKey}:part:20-30`]), 1000);
  const saved = JSON.parse(storage.get("soundalike:spicetify-cache:v9")).recommendations;
  assert.deepEqual(saved[`${bestCacheKey}:part:20-30`].value.query.part, [20, 30]);
  assert.equal(saved[bestCacheKey].value.query.part, undefined);

  // "whole preview" goes back to the saved list without asking again.
  app.partControls.clear.onclick();
  await waitFor(() => !app.currentPage.innerHTML.includes('class="sa-part-chip"') &&
    app.currentPage.innerHTML.includes('class="sa-part-open"'));
  assert.equal(app.bestRequests.length, 2);
  assert.equal(app.activeElement, app.partControls.open);
});

// The hosted part service cuts a part of the whole song from a recording it finds: GET /api/anysong/part.
function songPartFetch({ info = { ok: true, duration: 215, min_s: 10, max_s: 30 }, refuse = 0, unverified = false } = {}) {
  const base = partsFetch();
  return async (url) => {
    const params = new URL(url).searchParams;
    if (new URL(url).pathname !== "/api/anysong/part") return base(url);
    if (params.get("info")) return info ? response(200, info) : response(404, { ok: false, error: "unknown track" });
    if (refuse) return response(refuse, { ok: false, error: "no recording of this song could be verified against its preview" });
    const body = mainMatchesBody(params.get("lang"));
    body.query.source = "excerpt";
    body.query.parts = PARTS_INFO;
    body.results.main = [...body.results.main].reverse();
    if (unverified) body.fetch = { source: "youtube", verified: false };
    return response(200, body);
  };
}

const partServiceCalls = (app) =>
  app.bestRequests.map((url) => new URL(url)).filter((url) => url.pathname === "/api/anysong/part");

test("Match a part can pick any part of the whole song, and Apply asks the part service for that span", async () => {
  const app = await openPartsPage({ bestFetch: songPartFetch() });
  app.partControls.open.onclick();
  let html = app.currentPage.innerHTML;
  assert.match(html, /data-mode="preview" aria-pressed="true">The 30-second preview<\/button>/);
  assert.match(html, /data-mode="song" aria-pressed="false">Any part of the whole song/);
  assert.deepEqual(partServiceCalls(app), []);

  app.currentPage.querySelectorAll(".sa-part-mode")[1].onclick();
  await waitFor(() => /aria-label="Match a part of the song"/.test(app.currentPage.innerHTML));
  const info = partServiceCalls(app);
  assert.deepEqual(info.map((url) => Object.fromEntries(url.searchParams)),
    [{ id: String(mainMatchesBody().query.id), info: "1" }]);
  html = app.currentPage.innerHTML;
  // The timeline is the song's length; the part is on the 5-second grid, and the song is not played from here.
  assert.match(html, /<p class="sa-part-label">1:05–1:20 of the song · 15 s<\/p>/);
  assert.match(html, /<div class="sa-part-ticks" aria-hidden="true"><span>0:00<\/span><span>0:54<\/span><span>1:48<\/span><span>2:41<\/span><span>3:35<\/span><\/div>/);
  assert.doesNotMatch(html, /sa-part-play/);
  assert.deepEqual(app.partLengths.map((button) => button.dataset.length), ["10", "15", "20", "25", "30"]);

  app.partControls.apply.onclick();
  await waitFor(() => partServiceCalls(app).length === 2);
  assert.deepEqual(Object.fromEntries(partServiceCalls(app)[1].searchParams), {
    id: String(mainMatchesBody().query.id), start: "65", end: "80", k: "50", lang: "same",
  });
  await waitFor(() => /Matching 1:05–1:20 of the song/.test(app.currentPage.innerHTML));
  assert.equal(partParams(app).filter(Boolean).length, 0);

  // The chip's button goes back to the whole preview, which is asked of the matcher again.
  app.partControls.clear.onclick();
  await waitFor(() => !/class="sa-part-chip"/.test(app.currentPage.innerHTML));
  assert.equal(partServiceCalls(app).length, 2);
});

test("a part cut from a recording the service could not check says so on the chip", async () => {
  const app = await openPartsPage({ bestFetch: songPartFetch({ unverified: true }) });
  app.partControls.open.onclick();
  app.currentPage.querySelectorAll(".sa-part-mode")[1].onclick();
  await waitFor(() => /aria-label="Match a part of the song"/.test(app.currentPage.innerHTML));
  app.partControls.apply.onclick();
  await waitFor(() => /sa-part-unverified/.test(app.currentPage.innerHTML));
  assert.match(app.currentPage.innerHTML, /Matching 1:05–1:20 of the song/);
  assert.match(app.currentPage.innerHTML, /<span class="sa-part-unverified" title="[^"]*another master[^"]*">unverified recording<\/span>/);
});

test("a song the part service cannot cut says so and leaves the preview picker alone", async () => {
  const app = await openPartsPage({ bestFetch: songPartFetch({ info: null }) });
  app.partControls.open.onclick();
  app.currentPage.querySelectorAll(".sa-part-mode")[1].onclick();
  await waitFor(() => /Parts of the whole song aren&#39;t available right now\.|Parts of the whole song aren't available right now\./.test(app.currentPage.innerHTML));
  const html = app.currentPage.innerHTML;
  assert.match(html, /aria-label="Match a part of the preview"/);
  assert.doesNotMatch(html, /class="sa-part-mode"/);
  assert.equal(partServiceCalls(app).length, 1);

  const refused = await openPartsPage({ bestFetch: songPartFetch({ refuse: 404 }) });
  refused.partControls.open.onclick();
  refused.currentPage.querySelectorAll(".sa-part-mode")[1].onclick();
  await waitFor(() => /aria-label="Match a part of the song"/.test(refused.currentPage.innerHTML));
  refused.partControls.apply.onclick();
  await waitFor(() => /We couldn(&#39;|')t find a recording of this song to cut that part from\./.test(refused.currentPage.innerHTML));
});

test("a part's place is given in preview time when the server doesn't know the song's", async () => {
  const app = await openPartsPage({ fetch: { parts: { ...PARTS_INFO, song_offset_s: null } } });
  app.partControls.open.onclick();
  const html = app.currentPage.innerHTML;
  assert.match(html, /<p class="sa-part-label">0:10–0:20 of the preview · 10 s<\/p>/);
  assert.match(html, /<span>0:00<\/span><span>0:10<\/span><span>0:20<\/span><span>0:30<\/span>/);
  // Cancel closes the picker and asks nothing.
  app.partControls.cancel.onclick();
  assert.doesNotMatch(app.currentPage.innerHTML, /class="sa-part"/);
  assert.deepEqual(partParams(app), [null]);
});

test("a server that refuses the part answers for the whole preview and no chip stays", async () => {
  const storage = new Map();
  const app = await openPartsPage({ storage, fetch: { refuse: true } });
  app.partControls.open.onclick();
  app.partControls.apply.onclick();
  await waitFor(() => app.bestRequests.length === 3 &&
    app.currentPage.innerHTML.includes('class="sa-part-open"') &&
    !app.currentPage.innerHTML.includes('class="sa-part-chip"'));
  assert.deepEqual(partParams(app), [null, "10-20", null]);
  const saved = JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}").recommendations || {};
  assert.equal(saved[`${bestCacheKey}:part:10-20`], undefined);
});

test("a list saved before the server could match parts is asked for again once it can", async () => {
  const storage = new Map();
  const older = loadBestMatchesExtension({ storage, bestFetch: partsFetch({ parts: null }) });
  await older.run();
  await waitFor(() => Boolean(
    JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}").recommendations?.[bestCacheKey]), 1000);

  const app = loadBestMatchesExtension({ storage, bestFetch: partsFetch() });
  // The saved list shows first: nothing said yet that the server matches parts.
  await app.run();
  assert.equal(app.bestRequests.length, 0);
  assert.doesNotMatch(app.currentPage.innerHTML, /class="sa-part-open"/);
  // Another song's fresh answer says so, and the saved list is fetched once more.
  await app.run("spotify:track:other");
  await waitFor(() => app.bestRequests.length === 1);
  await app.run();
  await waitFor(() => app.bestRequests.length === 2 &&
    app.currentPage.innerHTML.includes('class="sa-part-open"'));
});

test("Play this part plays the song in Spotify from about that point and pauses after it", async () => {
  const app = await openPartsPage({ playerApi: true, timerScale: 0.001 });
  const seeks = [];
  let playing = false;
  Object.assign(app.player, {
    isPlaying: () => playing,
    play() {
      playing = true;
    },
    pause() {
      playing = false;
    },
    seek(ms) {
      seeks.push(ms);
    },
  });
  // Another song is playing: the seed starts first.
  app.player.data = { item: { uri: "spotify:track:elsewhere" } };
  app.partControls.open.onclick();
  assert.match(
    app.currentPage.innerHTML,
    /<button class="sa-part-play" type="button" title="Plays the song in Spotify from about where this part starts, then pauses or returns to where you were in it">Play this part<\/button>/,
  );
  const started = app.partControls.play.onclick();
  await waitFor(() => app.contextPlays.length === 1);
  app.player.data = { item: { uri: "spotify:track:test" } };
  await started;
  // 0:48 into the song plus 10 seconds into the preview.
  assert.deepEqual(seeks, [58000]);
  assert.equal(playing, true);
  await waitFor(() => !playing, 5000);
  // A song started for the part is only paused.
  assert.deepEqual(seeks, [58000]);
});

// A Spotify player with the seed as its current song. The position moves a
// quarter of a second each time it is read while playing, as the part's
// watcher reads it every quarter of a second.
function partPlayer(app, { position, playing, starts = true }) {
  const player = { position, playing, seeks: [] };
  Object.assign(app.player, {
    data: { item: { uri: "spotify:track:test" } },
    isPlaying: () => player.playing,
    getProgress() {
      if (player.playing) player.position += 250;
      return player.position;
    },
    play() {
      if (starts) player.playing = true;
    },
    pause() {
      player.playing = false;
    },
    seek(ms) {
      player.seeks.push(ms);
      player.position = ms;
    },
  });
  return player;
}

test("Play this part returns a song that was already playing to where it was, still playing", async () => {
  const app = await openPartsPage({ playerApi: true, timerScale: 0.001 });
  const player = partPlayer(app, { position: 150000, playing: true });
  app.partControls.open.onclick();
  await app.partControls.play.onclick();
  assert.equal(app.contextPlays.length, 0);
  assert.deepEqual(player.seeks, [58000]);
  await waitFor(() => player.seeks.length === 2, 5000);
  // The part is over: back to 2:30 (read a quarter second later), playing on.
  assert.deepEqual(player.seeks, [58000, 150250]);
  assert.equal(player.playing, true);
  assert.equal(app.notifications.length, 1);
});

test("Play this part returns a paused song to where it was, paused, also when the picker closes early", async () => {
  const app = await openPartsPage({ playerApi: true, timerScale: 0.001 });
  const player = partPlayer(app, { position: 100000, playing: false });
  app.partControls.open.onclick();
  await app.partControls.play.onclick();
  assert.equal(player.playing, true);
  await waitFor(() => player.seeks.length === 2, 5000);
  assert.deepEqual(player.seeks, [58000, 100000]);
  assert.equal(player.playing, false);

  // Played again and cancelled before the part is over.
  await app.partControls.play.onclick();
  assert.equal(player.playing, true);
  app.partControls.cancel.onclick();
  assert.deepEqual(player.seeks, [58000, 100000, 58000, 100000]);
  assert.equal(player.playing, false);
});

test("Play this part leaves the player alone once the listener moves in the song or pauses", async () => {
  const app = await openPartsPage({ playerApi: true, timerScale: 0.001 });
  const player = partPlayer(app, { position: 100000, playing: false });
  app.partControls.open.onclick();
  await app.partControls.play.onclick();
  await waitFor(() => player.position > 58000);
  // The listener jumps to the last chorus.
  player.position = 170000;
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.deepEqual(player.seeks, [58000]);
  assert.equal(player.playing, true);
  assert.ok(player.position > 170000);

  // Played again and paused by the listener: it stays where they paused it.
  await app.partControls.play.onclick();
  await waitFor(() => player.position > 58000 && player.position < 68000);
  player.playing = false;
  const pausedAt = player.position;
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.equal(player.playing, false);
  assert.equal(player.position, pausedAt);
  assert.equal(app.notifications.length, 1);
});

test("Play this part says so and puts the song back when Spotify does not start playing", async () => {
  const app = await openPartsPage({ playerApi: true, timerScale: 0.001 });
  const player = partPlayer(app, { position: 100000, playing: false, starts: false });
  app.partControls.open.onclick();
  await app.partControls.play.onclick();
  await waitFor(() => app.notifications.length === 2, 5000);
  assert.deepEqual(app.notifications[1], ["Spotify didn't start playing this part.", true]);
  assert.deepEqual(player.seeks, [58000, 100000]);
  assert.equal(player.playing, false);
});

function loadVersionedExtension(spicetifyVersion, spotifyVersion) {
  const urls = [];
  const app = loadExtension(async (url) => {
    urls.push(url);
    return response(200, { ok: false });
  }, { spicetifyVersion, spotifyVersion, contextMenuV2: true });
  return { app, urls };
}

test("stays off where old Spicetify would empty Spotify's right-click menu", async () => {
  for (const [spicetifyVersion, spotifyVersion] of [
    ["2.45.3", "1.3.5.3058"],
    ["2.46.0", "1.3.5.3058"],
    ["2.45.9", "1.3.6.100.g1234abcd"],
    ["1.2.0", "1.4.0.1"],
    ["v2.40.0", "2.0.0.1"],
  ]) {
    const { app, urls } = loadVersionedExtension(spicetifyVersion, spotifyVersion);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const label = `${spicetifyVersion} on ${spotifyVersion}`;
    assert.equal(app.registeredMenuItems, 0, label);
    assert.equal(app.nowPlayingMenuItems.length, 0, label);
    assert.equal(app.historyListeners.length, 0, label);
    assert.equal(app.songChangeListeners.length, 0, label);
    assert.deepEqual(urls, [], label);
    assert.equal(app.notifications.length, 1, label);
    const [message, isError, timeout] = app.notifications[0];
    assert.equal(
      message,
      `Find soundalikes is off: Spicetify ${spicetifyVersion} can't add ` +
        'right-click items on this Spotify version. Run "spicetify update" ' +
        "to turn it on.",
      label,
    );
    assert.equal(isError, false, label);
    assert.equal(timeout, 10000, label);
  }
});

test("adds the menu item when Spicetify can draw it or the versions are unknown", async () => {
  for (const [spicetifyVersion, spotifyVersion] of [
    ["2.46.1", "1.3.5.3058"],
    ["2.46.4", "1.3.7.1234.gabcdef01"],
    ["3.0.0-rc.1", "1.3.6.100"],
    ["2.45.3", "1.3.4.479"],
    ["2.45.3", "1.2.99.1"],
    ["2.45.3", "0.9.9"],
    [undefined, "1.3.5.3058"],
    ["Dev", "1.3.5.3058"],
    ["2.45.3", undefined],
    ["2.45.3", "unknown"],
  ]) {
    const { app, urls } = loadVersionedExtension(spicetifyVersion, spotifyVersion);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const label = `${spicetifyVersion} on ${spotifyVersion}`;
    assert.equal(app.registeredMenuItems, 1, label);
    assert.equal(app.nowPlayingMenuItems.length, 1, label);
    assert.equal(app.historyListeners.length, 1, label);
    assert.equal(app.songChangeListeners.length, 1, label);
    assert.deepEqual(urls, ["http://127.0.0.1:8787/health"], label);
    assert.deepEqual(app.notifications, [], label);
  }
});

const plain = (value) => JSON.parse(JSON.stringify(value));
const rowContent = (row) =>
  findElement(row.tree, (node) => node.props?.className === "sa-row-content");

test("plays Best matches on in the shown order from the chosen row", async () => {
  const app = loadBestMatchesExtension({ playerApi: true });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  await rowContent(app.rows[1]).props.onDoubleClick();
  assert.deepEqual(plain(app.contextPlays), [{
    context: {
      uri: "spotify:app:soundalike",
      pages: [{
        items: [{ uri: "spotify:track:best0" }, { uri: "spotify:track:best1" }],
      }],
    },
    origin: { featureIdentifier: "soundalike" },
    options: { skipTo: { index: 1, uri: "spotify:track:best1" } },
  }]);

  const playButton = findElement(
    app.rows[0].tree,
    (node) => node.props?.className === "sa-play",
  );
  await playButton.props.onClick({ stopPropagation() {} });
  await waitFor(() => app.contextPlays.length === 2);
  assert.deepEqual(
    plain(app.contextPlays[1].options),
    { skipTo: { index: 0, uri: "spotify:track:best0" } },
  );
  assert.deepEqual(app.played, []);
  assert.deepEqual(errorNotifications(app), []);
});

test("plays the Listeners also play list from its own tab", async () => {
  const app = loadBestMatchesExtension({ bestFetch: mainFetch, playerApi: true });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  app.tab("listeners").onclick();
  await waitFor(() => hasLog(app, "Listeners also play metadata settled"));

  await rowContent(app.rows[1]).props.onDoubleClick();
  assert.deepEqual(plain(app.contextPlays), [{
    context: {
      uri: "spotify:app:soundalike",
      pages: [{
        items: [{ uri: "spotify:track:sounds0" }, { uri: "spotify:track:best1" }],
      }],
    },
    origin: { featureIdentifier: "soundalike" },
    options: { skipTo: { index: 1, uri: "spotify:track:best1" } },
  }]);
});

test("leaves hidden, unmatched and repeated songs out of the played list", async () => {
  const app = loadBestMatchesExtension({ playerApi: true });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.equal(app.rows[2].dataset.uri, undefined, "row 2 has no Spotify match");

  // A second row resolving to the same Spotify song plays only once.
  app.rows[2].dataset.uri = "spotify:track:best0";
  await rowContent(app.rows[1]).props.onDoubleClick();
  assert.deepEqual(
    plain(app.contextPlays[0].context.pages[0].items),
    [{ uri: "spotify:track:best0" }, { uri: "spotify:track:best1" }],
  );

  app.rows[0].hidden = true;
  app.rows[2].hidden = true;
  await rowContent(app.rows[1]).props.onDoubleClick();
  assert.deepEqual(plain(app.contextPlays[1]), {
    context: {
      uri: "spotify:app:soundalike",
      pages: [{ items: [{ uri: "spotify:track:best1" }] }],
    },
    origin: { featureIdentifier: "soundalike" },
    options: { skipTo: { index: 0, uri: "spotify:track:best1" } },
  });
});

test("plays the original song, then the shown list, from the header", async () => {
  const app = loadBestMatchesExtension({ playerApi: true });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.match(
    app.currentPage.innerHTML,
    /<button class="sa-seed-play" type="button" title="Play [^"]+, then this list" aria-label="Play [^"]+, then this list"><svg[^>]*>.*<\/svg><\/button>/,
  );

  await app.seedPlayButton.onclick();
  assert.deepEqual(plain(app.contextPlays), [{
    context: {
      uri: "spotify:app:soundalike",
      pages: [{
        items: [
          { uri: "spotify:track:test" },
          { uri: "spotify:track:best0" },
          { uri: "spotify:track:best1" },
        ],
      }],
    },
    origin: { featureIdentifier: "soundalike" },
    options: { skipTo: { index: 0, uri: "spotify:track:test" } },
  }]);
  assert.deepEqual(app.played, []);
  assert.deepEqual(errorNotifications(app), []);
});

test("plays the original song alone when Spotify refuses the list", async () => {
  const app = loadBestMatchesExtension({ playerApi: "fails" });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  await app.seedPlayButton.onclick();
  assert.equal(app.contextPlays.length, 1);
  assert.deepEqual(app.played, ["spotify:track:test"]);
  assert.deepEqual(errorNotifications(app), []);
});

test("the header play button starts the original song while another list song plays", async () => {
  const app = loadBestMatchesExtension({ playerApi: true });
  let toggles = 0;
  app.player.isPlaying = () => true;
  app.player.togglePlay = () => { toggles += 1; };
  app.player.data = {
    item: { uri: "spotify:track:best0" },
    context_uri: "spotify:app:soundalike",
  };
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  assert.match(
    app.currentPage.innerHTML,
    /<button class="sa-seed-play" type="button" title="Play Blinding Lights, then this list" aria-label="Play Blinding Lights, then this list">/,
  );
  assert.equal(app.seedPlayButton.classList.contains("sa-paused-icon"), false);
  assert.equal(app.seedPlayButton.getAttribute("aria-label"), "Play Blinding Lights, then this list");
  assert.equal(app.seedPlayButton.getAttribute("title"), "Play Blinding Lights, then this list");

  await app.seedPlayButton.onclick();
  assert.equal(toggles, 0, "the other song keeps playing until the seed starts");
  assert.equal(app.contextPlays.length, 1);
  assert.deepEqual(
    plain(app.contextPlays[0].options),
    { skipTo: { index: 0, uri: "spotify:track:test" } },
  );
  assert.deepEqual(errorNotifications(app), []);
});

test("the header play button pauses and resumes only the original song", async () => {
  const app = loadBestMatchesExtension({ playerApi: true });
  let playing = true;
  let toggles = 0;
  app.player.isPlaying = () => playing;
  app.player.togglePlay = () => {
    toggles += 1;
    playing = !playing;
  };
  // The seed counts from any context, not just this page's list.
  app.player.data = {
    item: { uri: "spotify:track:test" },
    context_uri: "spotify:album:elsewhere",
  };
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  assert.match(
    app.currentPage.innerHTML,
    /<button class="sa-seed-play" type="button" title="Pause Blinding Lights" aria-label="Pause Blinding Lights">/,
  );
  assert.equal(app.seedPlayButton.classList.contains("sa-paused-icon"), true);
  assert.equal(app.seedPlayButton.getAttribute("aria-label"), "Pause Blinding Lights");

  await app.seedPlayButton.onclick();
  assert.equal(toggles, 1);
  assert.equal(app.contextPlays.length, 0);
  for (const listener of app.playPauseListeners) listener();
  assert.equal(app.seedPlayButton.classList.contains("sa-paused-icon"), false);
  assert.equal(app.seedPlayButton.getAttribute("aria-label"), "Resume Blinding Lights");
  assert.equal(app.seedPlayButton.getAttribute("title"), "Resume Blinding Lights");

  await app.seedPlayButton.onclick();
  assert.equal(toggles, 2);
  assert.equal(app.contextPlays.length, 0);
  for (const listener of app.playPauseListeners) listener();
  assert.equal(app.seedPlayButton.classList.contains("sa-paused-icon"), true);
  assert.equal(app.seedPlayButton.getAttribute("aria-label"), "Pause Blinding Lights");
});

test("plays the song alone when Spotify refuses the list", async () => {
  const app = loadBestMatchesExtension({ playerApi: "fails" });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  await rowContent(app.rows[1]).props.onDoubleClick();
  assert.equal(app.contextPlays.length, 1);
  assert.deepEqual(app.played, ["spotify:track:best1"]);
  assert.deepEqual(errorNotifications(app), []);
});

// Three Best matches; the third is still being matched to Spotify until
// `gate` resolves.
function loadLateMatchExtension(options = {}) {
  const slowSearch = "Late Song Slow Artist";
  const gate = deferred();
  const app = loadBestMatchesExtension({
    playerApi: true,
    timerScale: 0.01,
    bestFetch: async () => response(200, bestMatchesBody([
      { title: "Save Your Tears", artist: "The Weeknd", ranks: { melody: 1 } },
      { title: "Chanson Proche", artist: "Artiste Deux", ranks: { samples: 1 } },
      { title: "Late Song", artist: "Slow Artist", ranks: { melody: 2 } },
    ])),
    spotifyTracks: {
      "Save Your Tears The Weeknd":
        spotifyTrackFixture("Save Your Tears", "The Weeknd", "best0"),
      "Chanson Proche Artiste Deux":
        spotifyTrackFixture("Chanson Proche", "Artiste Deux", "best1"),
      [slowSearch]: spotifyTrackFixture("Late Song", "Slow Artist", "late0"),
    },
    async beforeGraphqlRequest(_definition, variables) {
      if (variables?.searchTerm === slowSearch) await gate.promise;
    },
    ...options,
  });
  return Object.assign(app, { gate });
}

async function playBeforeLastRowMatches(app) {
  await app.run();
  await waitFor(() => app.rows[1].dataset.uri === "spotify:track:best1");
  await rowContent(app.rows[0]).props.onDoubleClick();
  app.gate.resolve();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.equal(app.rows[2].dataset.uri, "spotify:track:late0");
}

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

test("starts the list at once and queues rows matched later after its last song", async () => {
  const app = loadLateMatchExtension();
  await playBeforeLastRowMatches(app);
  assert.deepEqual(plain(app.contextPlays), [{
    context: {
      uri: "spotify:app:soundalike",
      pages: [{
        items: [{ uri: "spotify:track:best0" }, { uri: "spotify:track:best1" }],
      }],
    },
    origin: { featureIdentifier: "soundalike" },
    options: { skipTo: { index: 0, uri: "spotify:track:best0" } },
  }], "playback starts without waiting for the row still matching");
  await pause(80);
  assert.deepEqual(app.queuedSongs, [], "the list still has songs to play first");

  // Another context reaching the same song leaves the queue alone.
  app.playerState.context = { uri: "spotify:playlist:elsewhere" };
  app.playerState.item = { uri: "spotify:track:best1" };
  app.songChangeListeners[0]();
  await pause(80);
  assert.deepEqual(app.queuedSongs, []);

  // So does skipping past the list's last song before the queue settles.
  app.playerState.context = { uri: "spotify:app:soundalike" };
  app.songChangeListeners[0]();
  app.playerState.item = { uri: "spotify:track:autoplay" };
  await pause(80);
  assert.deepEqual(app.queuedSongs, []);

  app.playerState.item = { uri: "spotify:track:best1" };
  app.songChangeListeners[0]();
  app.songChangeListeners[0]();
  await waitFor(() => app.queuedSongs.length === 1);
  assert.deepEqual(plain(app.queuedSongs), [[{ uri: "spotify:track:late0" }]]);
  await pause(80);
  app.songChangeListeners[0]();
  await pause(80);
  assert.equal(app.queuedSongs.length, 1, "late songs are queued once");
});

test("queues late rows again once when Spotify drops them", async () => {
  const app = loadLateMatchExtension({ dropFirstQueueAdd: true });
  await playBeforeLastRowMatches(app);
  app.playerState.item = { uri: "spotify:track:best1" };
  app.songChangeListeners[0]();
  await waitFor(() => app.queuedSongs.length === 2);
  assert.deepEqual(plain(app.queuedSongs), [
    [{ uri: "spotify:track:late0" }],
    [{ uri: "spotify:track:late0" }],
  ]);
  await pause(80);
  app.songChangeListeners[0]();
  await pause(80);
  assert.equal(app.queuedSongs.length, 2, "one retry at most");
});

test("queues nothing when every shown row was in the list", async () => {
  const app = loadBestMatchesExtension({ playerApi: true });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  await rowContent(app.rows[0]).props.onDoubleClick();
  app.playerState.item = { uri: "spotify:track:best1" };
  app.songChangeListeners[0]();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(app.queuedSongs, []);
});

async function queueLateRow(app) {
  await playBeforeLastRowMatches(app);
  app.playerState.item = { uri: "spotify:track:best1" };
  app.songChangeListeners[0]();
  await waitFor(() => app.queueState.some((item) => item.uri === "spotify:track:late0"));
}

test("takes songs it queued for a list out of the queue when another list starts", async () => {
  // A song the listener queued shares the queue with the late row.
  const app = loadLateMatchExtension({
    queued: [{ uri: "spotify:track:mine", uid: "q-mine" }],
  });
  await queueLateRow(app);
  assert.equal(app.storage.get("soundalike:late-queue:v1"), '["spotify:track:late0"]');

  // Queued songs play before the list's next song, so they leave first.
  await rowContent(app.rows[1]).props.onDoubleClick();
  assert.deepEqual(plain(app.removedFromQueue), [[{ uri: "spotify:track:late0" }]]);
  assert.deepEqual(plain(app.queueState), [{ uri: "spotify:track:mine", uid: "q-mine" }]);
  assert.equal(app.storage.has("soundalike:late-queue:v1"), false);
  assert.deepEqual(plain(app.contextPlays.at(-1).options), {
    skipTo: { index: 1, uri: "spotify:track:best1" },
  });
});

test("takes its queued songs out once playback leaves the list", async () => {
  const app = loadLateMatchExtension();
  await queueLateRow(app);

  // A queued song keeps the list as its context.
  app.playerState.item = { uri: "spotify:track:late0" };
  app.songChangeListeners[0]();
  await pause(20);
  assert.deepEqual(app.removedFromQueue, []);

  app.playerState.context = { uri: "spotify:playlist:elsewhere" };
  app.playerState.item = { uri: "spotify:track:other" };
  app.songChangeListeners[0]();
  await waitFor(() => app.removedFromQueue.length === 1);
  assert.deepEqual(plain(app.removedFromQueue), [[{ uri: "spotify:track:late0" }]]);
  assert.equal(app.storage.has("soundalike:late-queue:v1"), false);
});

test("removes songs queued before a Spotify restart and plays the list if removal fails", async () => {
  const storage = new Map([["soundalike:late-queue:v1", '["spotify:track:old"]']]);
  const app = loadBestMatchesExtension({
    playerApi: true,
    storage,
    queued: [
      { uri: "spotify:track:old", uid: "q-old" },
      { uri: "spotify:track:mine", uid: "q-mine" },
    ],
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  await rowContent(app.rows[0]).props.onDoubleClick();
  assert.deepEqual(plain(app.removedFromQueue), [[{ uri: "spotify:track:old", uid: "q-old" }]]);
  assert.deepEqual(plain(app.queueState), [{ uri: "spotify:track:mine", uid: "q-mine" }]);

  const broken = loadBestMatchesExtension({
    playerApi: true,
    removeFromQueueFails: true,
    storage: new Map([["soundalike:late-queue:v1", '["spotify:track:old"]']]),
    queued: [{ uri: "spotify:track:old", uid: "q-old" }],
  });
  await broken.run();
  await waitFor(() => hasLog(broken, "Best matches metadata settled"));
  // Spotify refusing the removal must not stop the list.
  await rowContent(broken.rows[0]).props.onDoubleClick();
  assert.equal(broken.removedFromQueue.length, 1);
  assert.equal(broken.contextPlays.length, 1);
  assert.deepEqual(broken.played, []);
  assert.equal(broken.storage.has("soundalike:late-queue:v1"), false);
});

test("Stems plays its songs inside the shown list", async () => {
  const app = loadBestMatchesExtension({
    playerApi: true,
    bestFetch: async (url) =>
      isDissect(url) ? response(200, dissectBody(908604612, 41)) : mainFetch(url),
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  app.tab("listeners").onclick();
  await waitFor(() => hasLog(app, "Listeners also play metadata settled"));
  stemsOpener(app.rows[0]).props.onClick(quietEvent());
  await waitFor(() => app.stemsPanel?.innerHTML.includes("How alike, part by part"));

  const [seed, match] = app.stemsButtons.play.slice(-2);
  await match.onclick();
  const listed = app.contextPlays.at(-1);
  const items = listed.context.pages[0].items.map((item) => item.uri);
  assert.equal(listed.context.uri, "spotify:app:soundalike");
  assert.equal(items[listed.options.skipTo.index], "spotify:track:sounds0");
  assert.equal(listed.options.skipTo.uri, "spotify:track:sounds0");

  await seed.onclick();
  const seeded = app.contextPlays.at(-1);
  assert.deepEqual(
    plain(seeded.context.pages[0].items.map((item) => item.uri)),
    plain(["spotify:track:test", ...items]),
  );
  assert.deepEqual(plain(seeded.options), { skipTo: { index: 0, uri: "spotify:track:test" } });
  assert.deepEqual(app.played, [], "nothing plays alone, so Spotify can't autoplay after it");
});

test("marks the row of the song that is playing", async () => {
  const app = loadBestMatchesExtension({ playingTrackUri: "spotify:track:best1" });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  const playing = () =>
    app.rows.map((row) => row.classList.contains("sa-row-playing"));
  assert.deepEqual(playing(), [false, true, false]);
  assert.match(
    app.currentPage.innerHTML,
    /\.sa-row\.sa-row-playing \.sa-title,\.sa-row\.sa-row-playing \.sa-rank\{color:var\(--spice-button,#1ed760\)\}/,
  );

  assert.equal(app.songChangeListeners.length, 1);
  app.player.data = { item: { uri: "spotify:track:best0" } };
  app.songChangeListeners[0]();
  assert.deepEqual(playing(), [true, false, false]);
  app.player.data = { item: { uri: "spotify:episode:podcast" } };
  app.songChangeListeners[0]();
  assert.deepEqual(playing(), [false, false, false]);
});

test("adds Find soundalikes to the player bar's song menu, which names no song", async () => {
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, recommendation);
  }, { contextMenuV2: true, playingTrackUri: "spotify:track:test" });
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(app.registeredMenuItems, 1);
  assert.equal(app.nowPlayingMenuItems.length, 1);
  const [item] = app.nowPlayingMenuItems;
  assert.equal(item.children, "Find soundalikes");
  assert.equal(item.leadingIcon, "enhance");
  // Menus that name their song keep the main item, including the player bar
  // once Spicetify passes its song.
  assert.equal(item.shouldAdd({ uri: "spotify:track:other" }), false);
  assert.equal(
    item.shouldAdd({ canToggleCanvas: true, item: { uri: "spotify:track:test" } }),
    false,
  );
  // Menus about no song at all stay untouched.
  assert.equal(item.shouldAdd({}), false);
  assert.equal(item.shouldAdd(undefined), false);
  // A podcast, or nothing, in the player bar is not a song.
  app.player.data = { item: { uri: "spotify:episode:podcast" } };
  assert.equal(item.shouldAdd({ canToggleCanvas: false }), false);
  app.player.data = null;
  assert.equal(item.shouldAdd({ canToggleCanvas: false }), false);

  app.player.data = { item: { uri: "spotify:track:test" } };
  assert.equal(item.shouldAdd({ canToggleCanvas: false }), true);
  // Clicks on other menus' contexts do nothing.
  item.onClick({ props: { uri: "spotify:track:other" } });
  item.onClick(undefined);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.deepEqual(app.history, []);
  item.onClick({ props: { canToggleCanvas: false }, trigger: "right-click" });
  await waitFor(() => app.history.includes("/soundalike"));
  assert.ok(app.graphqlRequests.some(
    ({ definition, variables }) =>
      definition?.name === "getTrack" && variables?.uri === "spotify:track:test",
  ));
});

test("keeps the main menu item when Spicetify has no low-level menu items", async () => {
  const app = loadExtension(async (url) => {
    if (url.endsWith("/health")) throw new TypeError("connection refused");
    return response(200, recommendation);
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(app.registeredMenuItems, 1);
  assert.equal(app.nowPlayingMenuItems.length, 0);
});

test("keeps the companion's Sounds like local next to Best matches", async () => {
  const app = loadBestMatchesExtension({ localCompanion: true, bestFetch: mainFetch });
  await app.run();
  await waitFor(() => app.feedback.panel.dataset.ready === "true");
  app.tabs[0].onclick();
  app.offerButton.onclick();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));

  app.tab("sounds").onclick();
  const html = app.currentPage.innerHTML;
  assert.match(html, /<div class="sa-kicker">SOUNDS LIKE · LOCAL ENGINE<\/div>/);
  assert.match(html, /Dual-Sonic64/);
  assert.doesNotMatch(html, /Sounds Only/);
  assert.match(html, /id="sa-tab-listeners"/);
});

test("asks the older Sounds like service only when Best matches fail", async () => {
  const served = loadBestMatchesExtension({ bestFetch: mainFetch });
  await served.run();
  await waitFor(() => hasLog(served, "Best matches metadata settled"));
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.deepEqual(
    served.urls.filter((url) => !url.endsWith("/health")),
    [],
    "the older Sounds like service is not asked",
  );
  assert.doesNotMatch(served.currentPage.innerHTML, /sa-tab-sounds/);

  const failed = loadBestMatchesExtension({ bestFetch: async () => noPreview() });
  await failed.run();
  await waitFor(() => failed.feedback.panel.dataset.ready === "true");
  assert.equal(
    failed.urls.filter((url) => url.includes("/api/spicetify_recommend")).length,
    1,
  );
  assert.match(failed.currentPage.innerHTML, /id="sa-tab-sounds"[^>]*aria-selected="true"/);
  assert.match(failed.currentPage.innerHTML, /Dual-Sonic64/);
});

// ---- Stems ----------------------------------------------------------------

function stemsLane(value) {
  return Buffer.from(Array.from({ length: 300 }, (_, index) =>
    (typeof value === "function" ? value(index) : value))).toString("base64");
}

// One song as /api/anysong/dissect sends it (stems.payload plus its source).
function dissectedSong(id, overrides = {}) {
  return {
    id,
    version: 1,
    seconds: 30,
    fps: 10,
    frames: 300,
    bpm: 171.4,
    key: { tonic: "F", mode: "minor", strength: 0.71 },
    beats: [0.35, 0.7, 1.05, 1.4],
    downbeats: [0.35],
    stems: ["vocals", "drums", "bass", "guitar", "piano", "other"].map((name) => ({
      name,
      present: name !== "guitar",
      balance_db: name === "guitar" ? -41.2 : -6.5,
      loudness: stemsLane(name === "guitar" ? 4 : 180),
    })),
    mix: stemsLane(200),
    db_range: 60,
    drums: {
      kick: stemsLane((index) => (index % 5 === 0 ? 220 : 0)),
      snare: stemsLane((index) => (index % 10 === 5 ? 200 : 0)),
      hats: stemsLane(20),
    },
    pattern: {
      kick: [255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0],
      snare: [0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0],
      hats: Array(16).fill(120),
    },
    pitch: {
      vocals: stemsLane((index) => (index < 100 ? 0 : 114 + (index % 8))),
      bass: stemsLane(0),
    },
    vocals: { median: "A3", range_st: 9.4, presence: 0.66, onsets_per_s: 3.1 },
    bass: { median: "F1", range_st: 5, onsets_per_s: 2.2, sub_share: 0.4 },
    drum_rates: { kick: 2, snare: 1, hats: null },
    source: "catalog",
    ...overrides,
  };
}

const gradedCompare = {
  facets: [
    { name: "key", label: "Key", value: 5, grade: 12 },
    { name: "vocals", label: "Vocals", value: 0.81, grade: 93 },
    { name: "groove", label: "Groove", value: 0.4, grade: null },
    { name: "drums", label: "Drums", value: 0.7, grade: 88 },
  ],
  graded: true,
  matched_on: ["vocals", "drums"],
};

function dissectBody(seedId, matchId, overrides = {}) {
  return {
    ok: true,
    songs: [dissectedSong(seedId), dissectedSong(matchId)],
    compare: gradedCompare,
    ...overrides,
  };
}

const isDissect = (url) => url.includes("/api/anysong/dissect");
const dissectUrl = (seedId, matchId) =>
  `https://soundalike.yassin.app/api/anysong/dissect?id=${seedId}&with=${matchId}`;
const stemsOpener = (row) =>
  findElement(row.tree, (node) => node.props?.className === "sa-dx-open");
const quietEvent = () => ({ stopPropagation() {} });

async function openListeners(bestFetch, options = {}) {
  const app = loadBestMatchesExtension({ bestFetch, ...options });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  app.tab("listeners").onclick();
  await waitFor(() => hasLog(app, "Listeners also play metadata settled"));
  return app;
}

test("Stems shows a hosted match next to its seed, part by part", async () => {
  const gate = deferred();
  const app = loadBestMatchesExtension({
    bestFetch: async (url) => {
      if (!isDissect(url)) {
        // Best matches rows without Deezer ids.
        return response(200, mainMatchesBody(new URL(url).searchParams.get("lang"), {
          main: bestFixture,
        }));
      }
      await gate.promise;
      return response(200, dissectBody(908604612, 41));
    },
  });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  // These Best rows carry no Deezer ids, so there is nothing to compare.
  assert.doesNotMatch(app.currentPage.innerHTML, /class="sa-list-head sa-with-stems"|class="sa-dx-head"/);
  assert.equal(stemsOpener(app.rows[0]), null);
  assert.equal(app.rows[0].classList.contains("sa-row-stems"), false);

  app.tab("listeners").onclick();
  await waitFor(() => hasLog(app, "Listeners also play metadata settled"));
  const list = app.currentPage;
  assert.match(
    list.innerHTML,
    /<div class="sa-list-head sa-with-stems"><div>#<\/div><div><\/div><div>Title<\/div><div class="sa-album-head">Album<\/div><div class="sa-match-head">Match<\/div><div class="sa-dx-head">Compare<\/div><\/div>/,
  );
  assert.equal(app.rows[0].classList.contains("sa-row-stems"), true);
  const opener = stemsOpener(app.rows[0]);
  assert.equal(opener.props.children, "Stems");
  assert.equal(opener.props["aria-label"], "Stems: compare Take My Breath with Blinding Lights");
  // The button's clicks and keys stay off the row, which would play the song.
  let stopped = 0;
  const event = { stopPropagation() { stopped += 1; } };
  opener.props.onKeyDown(event);
  opener.props.onDoubleClick(event);
  opener.props.onClick(event);
  assert.equal(stopped, 3);
  assert.deepEqual(app.played, []);

  assert.equal(list.hidden, true);
  const panel = app.stemsPanel;
  assert.ok(panel, "the Stems panel joins the results page");
  assert.match(
    panel.innerHTML,
    /<h2 class="sa-dx-title">Blinding Lights <span>vs<\/span> Take My Breath<\/h2>/,
  );
  assert.match(panel.innerHTML, /<div class="sa-state" role="status">Splitting both songs into instruments…/);
  assert.equal(app.activeElement, app.stemsButtons.back.at(-1));
  assert.equal(app.bestRequests.at(-1), dissectUrl(908604612, 41));

  gate.resolve();
  await waitFor(() => panel.innerHTML.includes("How alike, part by part"));
  const html = panel.innerHTML;
  assert.match(
    html,
    /<div class="sa-dx-matched"><span>Matched on<\/span><span class="sa-dx-chip">Vocals<\/span><span class="sa-dx-chip">Drums<\/span><\/div>/,
  );
  // Strongest first; a facet without a grade is left out rather than read as 0.
  const labels = [...html.matchAll(/<span class="sa-dx-facet-label"[^>]*>([^<]+)<\/span>/g)]
    .map((match) => match[1]);
  assert.deepEqual(labels, ["Vocals", "Drums", "Key"]);
  assert.match(
    html,
    /<span class="sa-dx-bar" title="More alike than 93% of typical match pairs"><span style="width:93%"><\/span><\/span>/,
  );
  // Per song: the whole mix, six stems and three drum lanes.
  assert.equal((html.match(/<div class="sa-dx-lane[" ]/g) || []).length, 20);
  assert.equal((html.match(/<div class="sa-dx-lane sa-dx-absent">/g) || []).length, 2);
  assert.match(
    html,
    /<div class="sa-dx-lane sa-dx-absent"><div class="sa-dx-lane-label">Guitar<span>not in this song<\/span><\/div>/,
  );
  assert.match(html, /<div class="sa-dx-lane-label">Vocals<span>\u22126\.5 dB vs mix<\/span><\/div>/);
  assert.match(html, /<div class="sa-dx-lane-label">Synths &amp; other<span>/);
  assert.match(html, /<div class="sa-dx-lane-label">Kick<span>2\.0 hits\/s<\/span><\/div>/);
  assert.match(html, /<div class="sa-dx-lane-label">Hats<\/div>/);
  // Sung frames draw a melody line; a bass with no pitched frames draws none.
  assert.equal((html.match(/class="sa-dx-pitch"/g) || []).length, 2);
  assert.match(
    html,
    /<span class="sa-tag">171 BPM<\/span><span class="sa-tag">F minor<\/span><span class="sa-tag">Vocals around A3 · 9-semitone range<\/span><span class="sa-tag">Bass around F1<\/span>/,
  );
  assert.equal((html.match(/class="sa-dx-step/g) || []).length, 96);
  assert.match(html, /Measured on each song's 30-second Deezer preview\. From earlier dissections\./);
  assert.doesNotMatch(html, /NaN|undefined|null/);

  const plays = app.stemsButtons.play.slice(-2);
  assert.deepEqual(
    plays.map((button) => button.dataset.uri),
    ["spotify:track:test", "spotify:track:sounds0"],
  );
  await plays[1].onclick();
  assert.deepEqual(app.played, ["spotify:track:sounds0"]);

  // Back brings the list back and returns focus to where it was.
  const openedFrom = app.tab("listeners");
  app.stemsButtons.back.at(-1).onclick();
  assert.equal(app.stemsPanel, undefined);
  assert.equal(list.hidden, false);
  assert.equal(app.activeElement, openedFrom);

  // The same pair opens again from memory; Escape closes it too.
  const requests = app.bestRequests.length;
  stemsOpener(app.rows[0]).props.onClick(quietEvent());
  await waitFor(() => app.stemsPanel?.innerHTML.includes("How alike, part by part"));
  assert.equal(app.bestRequests.length, requests);
  app.stemsPanel.onkeydown({ key: "Tab", preventDefault() {} });
  assert.ok(app.stemsPanel);
  app.stemsPanel.onkeydown({ key: "Escape", preventDefault() {} });
  assert.equal(app.stemsPanel, undefined);
  assert.equal(list.hidden, false);

  // Leaving the results page takes Stems with it.
  stemsOpener(app.rows[1]).props.onClick(quietEvent());
  assert.ok(app.stemsPanel);
  app.navigate("/");
  assert.equal(app.resultsHost, undefined);
});

test("Stems explains failures, waits out a busy dissector and shows raw measures", async () => {
  let dissects = 0;
  const app = await openListeners(async (url) => {
    if (!isDissect(url)) return mainFetch(url);
    dissects += 1;
    if (dissects === 1) {
      return response(404, { ok: false, error: "this song has not been dissected yet" });
    }
    if (dissects === 2) {
      return response(503, { ok: false, error: "the GPU is busy, retry shortly" });
    }
    return response(200, dissectBody(908604612, 42, {
      songs: [
        dissectedSong(908604612, { source: "live", ms: 8400 }),
        dissectedSong(42, { source: "cache", stems: [], drums: {}, pattern: {}, bpm: null }),
      ],
      compare: {
        graded: false,
        matched_on: [],
        facets: [
          { name: "vocals", label: "Vocals", value: 0.812, grade: null },
          { name: "key", label: "Key", value: 2, grade: null },
          { name: "vocal_pitch", label: "Vocal register", value: 1, grade: null },
          { name: "vocal_presence", label: "Vocal presence", value: 0.25, grade: null },
          { name: "balance", label: "Mix balance", value: 3.2, grade: null },
          { name: "groove", label: "Groove", value: null, grade: null },
        ],
      },
    }));
  }, { timerScale: 0.01 });

  stemsOpener(app.rows[1]).props.onClick(quietEvent());
  const panel = app.stemsPanel;
  await waitFor(() => panel.innerHTML.includes("sa-state-error"));
  assert.equal(app.bestRequests.at(-1), dissectUrl(908604612, 42));
  assert.match(panel.innerHTML, /These songs haven't been dissected yet\./);
  assert.match(panel.innerHTML, /<button class="sa-dx-retry" type="button">Try again<\/button>/);
  assert.equal(app.activeElement, app.stemsButtons.back.at(-1));

  // A failed pair is forgotten, so Try again asks again; 503 is retried quietly.
  app.stemsButtons.retry.at(-1).onclick();
  assert.match(panel.innerHTML, /Splitting both songs into instruments/);
  await waitFor(() => panel.innerHTML.includes("How alike, part by part"));
  assert.equal(dissects, 3);
  assert.equal(app.bestRequests.filter(isDissect).length, 3);
  const html = panel.innerHTML;
  assert.doesNotMatch(html, /Matched on|sa-dx-strong/);
  const readings = [...html.matchAll(/<span class="sa-dx-facet-value"[^>]*>([^<]+)<\/span>/g)]
    .map((match) => match[1]);
  assert.deepEqual(
    readings,
    ["0.81", "2 steps apart", "1 semitone apart", "25 pts apart", "3.2 dB apart"],
  );
  assert.match(html, /Grades arrive once the dissector is calibrated\./);
  assert.match(html, /Dissected just now in 8\.4 s\./);
  // A song with no stems still shows its whole mix, and no drum pattern.
  assert.equal((html.match(/<div class="sa-dx-lane[" ]/g) || []).length, 11);
  assert.match(html, /No steady drum pattern in this preview\./);
  assert.doesNotMatch(html, /NaN|undefined/);
  assert.deepEqual(errorNotifications(app), []);
});

test("Stems gives up on a dissector that stays busy and reads each failure", async () => {
  const failures = [
    [404, "song dissection is not enabled", "Stems aren't switched on for the hosted library yet."],
    [404, "no preview available for this track", "One of these songs has no Deezer preview to dissect."],
    [429, "too many requests", "You're going a bit fast. Wait a few seconds and try again."],
    [503, "the GPU is busy, retry shortly", "The dissector is busy right now. Try again in a moment."],
    [504, "timed out waiting for the dissection", "Dissecting took too long. Try again."],
    [200, "", "Stems are unavailable right now. Try again in a moment."],
  ];
  let failure;
  let calls = 0;
  const app = await openListeners(async (url) => {
    if (!isDissect(url)) return mainFetch(url);
    calls += 1;
    const [status, error] = failure;
    // A 200 with one song is a broken answer, not a dissection.
    return status === 200
      ? response(200, { ok: true, songs: [dissectedSong(908604612)] })
      : response(status, { ok: false, error });
  }, { timerScale: 0.01 });

  for (const [status, error, message] of failures) {
    failure = [status, error];
    calls = 0;
    const retry = app.stemsButtons.retry.at(-1);
    if (app.stemsPanel) retry.onclick();
    else stemsOpener(app.rows[0]).props.onClick(quietEvent());
    await waitFor(() => app.stemsPanel.innerHTML.includes("sa-state-error"));
    assert.ok(app.stemsPanel.innerHTML.includes(message), `${status} ${error}`);
    assert.equal(calls, status === 503 ? 4 : 1, `${status} attempts`);
  }
});

test("Stems compares Best matches rows but never the companion's local list", async () => {
  const hosted = loadBestMatchesExtension({
    bestFetch: async (url) => (isDissect(url)
      ? response(200, dissectBody(908604612, 31))
      : mainFetch(url)),
  });
  await hosted.run();
  await waitFor(() => hasLog(hosted, "Best matches metadata settled"));
  assert.match(
    hosted.currentPage.innerHTML,
    /<div class="sa-album-head">Album<\/div><div class="sa-match-head">Match<\/div><div class="sa-dx-head">Compare<\/div><\/div>/,
  );
  stemsOpener(hosted.rows[0]).props.onClick(quietEvent());
  await waitFor(() => hosted.stemsPanel?.innerHTML.includes("How alike, part by part"));
  assert.equal(hosted.bestRequests.at(-1), dissectUrl(908604612, 31));

  const local = loadBestMatchesExtension({ localCompanion: true, bestFetch: mainFetch });
  await local.run();
  await waitFor(() => local.feedback.panel.dataset.ready === "true");
  local.tabs[0].onclick();
  local.offerButton.onclick();
  await waitFor(() => hasLog(local, "Best matches metadata settled"));
  local.tab("sounds").onclick();
  await new Promise((resolve) => setTimeout(resolve, 10));
  const html = local.currentPage.innerHTML;
  assert.match(html, /SOUNDS LIKE · LOCAL ENGINE/);
  assert.doesNotMatch(html, /class="sa-list-head sa-with-stems"|class="sa-dx-head"/);
  for (const row of local.rows) {
    assert.equal(row.tree ? stemsOpener(row) : null, null);
  }
  assert.equal(local.bestRequests.filter(isDissect).length, 0);
});

test("shows each hosted match's sound match as a bar next to Stems", async () => {
  const app = await openListeners(async (url) => response(200, mainMatchesBody(
    new URL(url).searchParams.get("lang"),
    {
      listeners: listenersFixture.map((item, index) => ({ ...item, match: [87, 140, 3][index] })),
      main: mainFixture.map((item, index) => ({ ...item, match: ["50", 0, 9][index] })),
    },
  )));
  const matchOf = (row) => findElement(row.tree, (node) => node.props?.className === "sa-match");
  const bar = matchOf(app.rows[0]);
  assert.equal(bar.props["aria-label"], "Sound match 87%: sounds more alike than 87% of typical matches");
  assert.equal(bar.props.title, bar.props["aria-label"]);
  assert.equal(findElement(bar, (node) => node.type === "i").props.style.width, "87%");
  assert.equal(findElement(bar, (node) => node.props?.className === "sa-match-value").props.children, "87%");
  // Out of range: the cell stays, empty, so the columns line up.
  assert.equal(matchOf(app.rows[1]).props["aria-label"], undefined);
  assert.equal(matchOf(app.rows[1]).props.children, undefined);

  const settledBest = () =>
    app.logs.filter((line) => line.includes("Best matches metadata settled")).length;
  app.tab("best").onclick();
  await waitFor(() => settledBest() === 2);
  assert.equal(matchOf(app.rows[0]).props["aria-label"], undefined, "a string is not a sound match");
  assert.equal(
    findElement(matchOf(app.rows[1]), (node) => node.type === "i").props.style.width,
    "0%",
  );
});

test("the bar shows the overall match, the sound match moves to its tooltip, and a guessed language says so", async () => {
  const app = await openListeners(async (url) => {
    const body = mainMatchesBody(new URL(url).searchParams.get("lang"), {
      listeners: listenersFixture.map((item, index) => ({
        ...item, match: [40, 93, 12][index], overall: [91, 88, 101][index],
      })),
    });
    body.query.language_guessed = true;
    return response(200, body);
  });
  const matchOf = (row) => findElement(row.tree, (node) => node.props?.className === "sa-match");
  const bar = matchOf(app.rows[0]);
  assert.equal(
    bar.props["aria-label"],
    "Match 91%: how strongly Soundalike ranks it for this song. " +
      "Sound match 40%: sounds more alike than 40% of typical matches",
  );
  assert.equal(findElement(bar, (node) => node.type === "i").props.style.width, "91%");
  assert.equal(findElement(bar, (node) => node.props?.className === "sa-match-value").props.children, "91%");
  // An overall match out of range falls back to the sound match.
  assert.equal(
    findElement(matchOf(app.rows[1]), (node) => node.props?.className === "sa-match-value").props.children,
    "88%",
  );
  assert.equal(
    findElement(matchOf(app.rows[1]), (node) => node.type === "i").props.style.width,
    "88%",
  );
  assert.match(app.currentPage.innerHTML, /English \(best guess\) · other languages left out/);
});

// The signed runtime Marketplace's bootstrap injects (releases/stable-2.json).
// Its commit can live only in a pull request ref, so fetch it if needed.
function signedRuntimeSource() {
  const stable = JSON.parse(fs.readFileSync(
    new URL("../../integrations/spicetify/releases/stable-2.json", import.meta.url),
    "utf8",
  ));
  const commit = stable.payload.runtime.url.match(/\/([a-f0-9]{40})\//)[1];
  const spec = `${commit}:integrations/spicetify/soundalike.js`;
  const cwd = fileURLToPath(new URL("../..", import.meta.url));
  try {
    return execFileSync("git", ["show", spec], { cwd, stdio: ["ignore", "pipe", "ignore"] })
      .toString("utf8");
  } catch {
    execFileSync(
      "git",
      ["fetch", "--quiet", "--no-tags", "https://github.com/yassinsolim/soundalike.git", commit],
      { cwd, stdio: "ignore" },
    );
    return execFileSync("git", ["show", spec], { cwd }).toString("utf8");
  }
}

test("the first runtime copy keeps the slot when Marketplace injects another version", async () => {
  const versionLine = /const RUNTIME_SEMANTIC_VERSION = "([^"]+)";/;
  const localVersion = extensionSource.match(versionLine)[1];
  const app = loadExtension(async () => response(200, { ok: false }), {
    spicetifyLate: true,
    contextMenuV2: true,
  });
  assert.equal(app.registeredMenuItems, 0);
  // Spicetify finishes starting just before the other copy runs, which let
  // that copy register first whenever its readiness check came first.
  app.spicetifyReady();
  // The signed runtime, or once this file is the signed release, a renamed copy.
  const signed = signedRuntimeSource();
  const other = signed.match(versionLine)[1] === localVersion
    ? extensionSource.replace(versionLine, `const RUNTIME_SEMANTIC_VERSION = "${localVersion}-other";`)
    : signed;
  assert.notEqual(other.match(versionLine)[1], localVersion);
  app.runScript(other);
  assert.equal(app.registeredMenuItems, 0, "the other copy steps aside");
  await waitFor(() => app.registeredMenuItems === 1, 1500);
  assert.equal(app.runtimeVersion, localVersion);
  assert.equal(app.nowPlayingMenuItems.length, 1);
});

test("refetches a saved Best matches list that predates song ids, once", async () => {
  const storage = new Map();
  const { id: _id, ...queryWithoutId } = bestSeedQuery;
  const first = loadBestMatchesExtension({
    storage,
    bestFetch: async () => response(200, bestMatchesBody(bestFixture, { query: queryWithoutId })),
  });
  await first.run();
  await waitFor(() => hasLog(first, "Best matches metadata settled"));
  await new Promise((resolve) => setTimeout(resolve, 10));
  const saved = () => JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}");
  await waitFor(() => Boolean(saved().recommendations?.[bestCacheKey]), 1000);
  assert.equal(saved().recommendations[bestCacheKey].value.query.id, undefined);

  const second = loadBestMatchesExtension({ storage });
  await second.run();
  await waitFor(() => hasLog(second, "Best matches metadata settled"));
  assert.equal(second.bestRequests.length, 1);
  await waitFor(() => saved().recommendations[bestCacheKey].value.query.id === 908604612, 1000);

  const third = loadBestMatchesExtension({
    storage,
    bestFetch: async () => response(500, { ok: false }),
  });
  await third.run();
  await waitFor(() => hasLog(third, "Best matches metadata settled"));
  assert.deepEqual(third.bestRequests, []);
});
const settledCount = (app, label = "Best matches") =>
  app.logs.filter((line) => line.includes(`${label} metadata settled`)).length;

test("Show more adds the next songs from the answer it already has", async () => {
  const app = loadSpotifyGapsExtension({ count: 50, missing: [3] });
  await app.run();
  await waitFor(() => settledCount(app) === 1);
  assert.equal(new URL(app.bestRequests[0]).searchParams.get("k"), "50");
  assert.deepEqual(shownIndexes(app), [0, 1, 2, ...upTo(17, 4)]);
  assert.equal(app.moreButton.hidden, false);
  assert.equal(app.moreButton.textContent, "Show more");

  app.moreButton.onclick();
  assert.equal(app.moreButton.disabled, true, "it says the next songs are on their way");
  await waitFor(() => settledCount(app) === 2);
  assert.deepEqual(shownIndexes(app), [0, 1, 2, ...upTo(37, 4)]);
  assert.deepEqual(shownIndexes(app).map((index) => rankOf(app.rows[index])), upTo(40));
  assert.equal(app.moreButton.hidden, false);
  assert.equal(app.moreButton.disabled, false);

  app.moreButton.onclick();
  await waitFor(() => settledCount(app) === 3);
  assert.equal(shownIndexes(app).length, 49);
  assert.equal(app.moreButton.hidden, true, "every song is shown or known to be missing");
  assert.equal(app.listNote.textContent, "Not found on Spotify, so left out: Song 3 · Artist 3");
  // One ranking for the whole list, and each song looked up on Spotify once.
  assert.equal(app.bestRequests.length, 1);
  const searches = app.graphqlRequests
    .filter(({ definition }) => definition?.name === "searchModalResults")
    .map(({ variables }) => variables.searchTerm);
  assert.equal(new Set(searches).size, searches.length);

  // The longer list is still there after another tab was open.
  app.tab("listeners").onclick();
  app.tab("best").onclick();
  await waitFor(() => settledCount(app) === 4);
  assert.equal(shownIndexes(app).length, 49);
});

test("hides Show more when the first page holds every song", async () => {
  const app = loadSpotifyGapsExtension({ count: 12 });
  await app.run();
  await waitFor(() => settledCount(app) === 1);
  assert.equal(shownIndexes(app).length, 12);
  assert.equal(app.moreButton.hidden, true);
});

test("a Spotify search that never answers can't keep the hosted list empty", async () => {
  const app = loadSpotifyGapsExtension({
    count: 30,
    timerScale: 0.01,
    beforeGraphqlRequest(definition) {
      return definition?.name === "searchModalResults" ? new Promise(() => {}) : undefined;
    },
  });
  await app.run();
  // After the first lookup's patience every row shows, unmatched.
  await waitFor(() => shownIndexes(app).length === 20, 1000);
  assert.deepEqual(shownIndexes(app), upTo(20, 0));
  assert.equal(app.rows[0].dataset.uri, undefined);
  const play = findElement(app.rows[7].tree, (node) => node.props?.className === "sa-play");
  assert.equal(play.props.children, "›", "an unmatched row opens a Spotify search");
  await waitFor(() => settledCount(app) === 1, 2000);
  assert.equal(app.listNote.hidden, true);
  assert.equal(app.moreButton.hidden, false);
});

test("a result row survives Spotify's right-click menu failing to render", async () => {
  const app = loadBestMatchesExtension({ nativeMenus: true, reactComponent: true });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  const tree = app.rows[0].tree;
  assert.equal(typeof tree.type, "function");
  assert.equal(tree.type.name, "SoundalikeRowBoundary");
  const boundary = new tree.type(tree.props);
  assert.equal(boundary.render(), tree.props.children, "the row with its menu, while that works");
  assert.ok(findElement(tree.props.children, (node) => node.type === app.components.RightClickMenu));
  boundary.state = tree.type.getDerivedStateFromError(new Error("menu failed"));
  const plain = boundary.render();
  assert.equal(plain.props.className, "sa-row-content", "the row alone once the menu failed");
  assert.equal(findElement(plain, (node) => node.type === app.components.RightClickMenu), null);

  // Once it failed, rows are drawn without the menu.
  boundary.componentDidCatch(new Error("menu failed"));
  app.tab("listeners").onclick();
  app.tab("best").onclick();
  await waitFor(() => settledCount(app) === 2);
  assert.equal(app.rows[0].tree.props.className, "sa-row-content");
});

test("mounts inside Spotify's main view panel when the client has one", async () => {
  const app = loadBestMatchesExtension({ mainViewPanel: true });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  const host = app.resultsHost;
  assert.equal(host.parentElement, app.mainViewPanel);
  assert.equal(host.style.position, "absolute");
  assert.equal(host.style.inset, "0");
  assert.equal(host.style.zIndex, "1");
  assert.equal(host.style.left, undefined, "the panel places it, not the window");
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");

  app.navigate("/album/elsewhere");
  assert.deepEqual(app.mainViewPanel.children, []);
});

test("passes over a main element a theme collapsed", async () => {
  const app = loadBestMatchesExtension({ collapsedMain: true });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  const host = app.resultsHost;
  assert.equal(host.style.position, "fixed");
  assert.equal(host.style.height, "720px", "the page takes the box of the container that has one");
  assert.equal(host.style.width, "1200px");
});

test("Melody match shows the fused melody and sample list from the same answer", async () => {
  const storage = new Map();
  const app = loadBestMatchesExtension({ storage, bestFetch: mainFetch });
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.equal(storage.get("soundalike:view:v1"), undefined);

  app.tab("melody").onclick();
  await waitFor(() => hasLog(app, "Melody match metadata settled"));
  const html = app.currentPage.innerHTML;
  assert.match(html, /<div class="sa-kicker">MELODY MATCH · HOSTED LIBRARY<\/div>/);
  assert.match(html, /class="sa-panel sa-view-melody" id="sa-panel" role="tabpanel" aria-labelledby="sa-tab-melody"/);
  assert.match(
    html,
    /<p class="sa-blurb">Likely covers, samples and shared melodies first, from the melody and sample matches fused into one ranking, then similar-sounding songs by artists this song's listeners also play, marked Listeners also play\. Turn on Audio only to leave those out\.<\/p>/,
  );
  assert.match(html, /<span class="sa-tag">Melody \+ samples<\/span><span class="sa-tag">In our library<\/span>/);
  assert.match(html, /English · other languages left out/);
  // Rows say which channels placed them, and which ones the listeners placed.
  assert.match(html, /<span class="sa-why"> · melody #1 · samples #3<\/span>/);
  assert.match(html, /class="sa-basis"[^>]*>Listeners also play<\/span> · samples #2<\/span>/);
  assert.equal(app.rows[0].dataset.uri, "spotify:track:best0");
  assert.equal(app.rows[1].dataset.uri, "spotify:track:best1");
  assert.equal(app.bestRequests.length, 1, "all three tabs read one answer");
  assert.equal(storage.get("soundalike:view:v1"), "melody");

  // The next search opens on the tab chosen last.
  const next = loadBestMatchesExtension({ storage, bestFetch: mainFetch });
  await next.run();
  await waitFor(() => hasLog(next, "Melody match metadata settled"));
  assert.match(next.currentPage.innerHTML, /id="sa-tab-melody"[^>]*aria-selected="true"/);
  assert.ok(!hasLog(next, "Best matches metadata settled"));
});

test("leaves Melody match out for a server whose Best matches is that list", async () => {
  const app = loadBestMatchesExtension();
  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.doesNotMatch(app.currentPage.innerHTML, /id="sa-tab-melody"/);
});

test("Audio only describes Melody match as audio alone", async () => {
  const storage = new Map([["soundalike:audio-only:v1", "true"], ["soundalike:view:v1", "melody"]]);
  const app = loadBestMatchesExtension({
    storage,
    bestFetch: async () => response(200, mainMatchesBody("same", { best: bestFixture })),
  });
  await app.run();
  await waitFor(() => hasLog(app, "Melody match metadata settled"));
  assert.match(
    app.currentPage.innerHTML,
    /<p class="sa-blurb">Likely covers, samples and shared melodies: the melody and sample matches fused into one ranking, by audio alone\.<\/p>/,
  );
  assert.equal(new URL(app.bestRequests[0]).searchParams.get("scene"), "0");
});

test("the top bar button and Recent bring earlier searches back without asking again", async () => {
  const storage = new Map();
  const app = loadBestMatchesExtension({ storage, bestFetch: mainFetch });
  assert.equal(app.topbarButtons.length, 1);
  assert.equal(app.topbarButtons[0].label, "Soundalike results");

  await app.run("spotify:track:first");
  await waitFor(() => settledCount(app) === 1);
  assert.equal(
    JSON.stringify(app.historyEntries.at(-1)),
    JSON.stringify({
      pathname: "/soundalike",
      search: "?song=first",
      state: { soundalike: true, seed: "spotify:track:first" },
    }),
  );
  await app.run("spotify:track:second");
  await waitFor(() => settledCount(app) === 2);
  assert.equal(app.bestRequests.length, 2);
  const saved = JSON.parse(storage.get("soundalike:history:v1"));
  assert.deepEqual(saved.map((item) => item.uri), ["spotify:track:second", "spotify:track:first"]);
  assert.deepEqual(saved[0], {
    uri: "spotify:track:second", title: "Blinding Lights", artist: "The Weeknd", image: "",
  });

  // Elsewhere in Spotify, the button returns to the page as it was.
  app.navigate("/album/elsewhere");
  assert.equal(app.currentPage, undefined);
  app.topbarButtons[0].onClick();
  await waitFor(() => app.currentPage !== undefined);
  assert.equal(app.history.at(-1), "/soundalike");
  assert.equal(app.historyEntries.at(-1).state.seed, "spotify:track:second");
  await waitFor(() => settledCount(app) === 3);

  // Recent lists both searches; the other one reopens from this session.
  const html = app.currentPage.innerHTML;
  assert.match(html, /<button class="sa-recent-toggle" type="button" aria-expanded="false"/);
  assert.match(html, /<section class="sa-recent" hidden aria-label="Recent searches">/);
  assert.equal(app.recentPanel.hidden, true);
  app.recentToggle.onclick();
  assert.equal(app.recentPanel.hidden, false);
  assert.equal(app.recentToggle.attributes["aria-expanded"], "true");
  assert.deepEqual(
    app.recentItems.map((item) => item.dataset.uri),
    ["spotify:track:second", "spotify:track:first"],
  );
  assert.match(html, /data-uri="spotify:track:second" aria-current="true"/);
  const notices = app.notifications.length;
  app.recentItems[1].onclick();
  await waitFor(() => settledCount(app) === 4);
  assert.match(app.currentPage.innerHTML, /data-uri="spotify:track:first" aria-current="true"/);
  assert.equal(app.historyEntries.at(-1).state.seed, "spotify:track:first");
  assert.equal(app.bestRequests.length, 2, "nothing was asked of the matcher again");
  assert.equal(app.notifications.length, notices, "and nothing was announced");
});

test("Spotify's Back reopens the search its history entry names", async () => {
  const app = loadBestMatchesExtension({ bestFetch: mainFetch });
  await app.run("spotify:track:first");
  await waitFor(() => settledCount(app) === 1);
  app.moreButton.hidden = false;
  app.tab("listeners").onclick();
  await waitFor(() => settledCount(app, "Listeners also play") === 1);
  await app.run("spotify:track:second");
  await waitFor(() => settledCount(app, "Listeners also play") === 2);
  assert.match(app.currentPage.innerHTML, /data-uri="spotify:track:second" aria-current="true"/);

  app.back();
  await waitFor(() => settledCount(app, "Listeners also play") === 3);
  assert.match(app.currentPage.innerHTML, /data-uri="spotify:track:first" aria-current="true"/);
  assert.match(app.currentPage.innerHTML, /class="sa-panel sa-view-listeners"/);
  assert.equal(app.bestRequests.length, 2);
  assert.deepEqual(app.history, ["/soundalike", "/soundalike"]);
});

test("a restart reopens the latest search from the saved lists", async () => {
  const storage = new Map();
  const first = loadBestMatchesExtension({ storage, bestFetch: mainFetch });
  await first.run();
  await waitFor(() => hasLog(first, "Best matches metadata settled"));
  await waitFor(() => Boolean(
    JSON.parse(storage.get("soundalike:spicetify-cache:v9") || "{}").recommendations?.[bestCacheKey]), 1000);

  const second = loadBestMatchesExtension({
    storage,
    bestFetch: async () => response(500, { ok: false }),
  });
  second.topbarButtons[0].onClick();
  await waitFor(() => hasLog(second, "Best matches metadata settled"));
  assert.deepEqual(second.bestRequests, []);
  assert.deepEqual(second.history, ["/soundalike"]);
  assert.deepEqual(second.notifications, []);
  assert.equal(second.rows[0].dataset.uri, "spotify:track:best0");
});

test("the page before any search says how to start one, and Clear empties Recent", async () => {
  const storage = new Map();
  const app = loadBestMatchesExtension({ storage, bestFetch: mainFetch });
  app.topbarButtons[0].onClick();
  await waitFor(() => app.currentPage !== undefined);
  assert.match(app.currentPage.innerHTML, /Right-click a song and choose Find soundalikes\./);
  assert.doesNotMatch(app.currentPage.innerHTML, /class="sa-recent-item"|class="sa-tab"/);

  await app.run();
  await waitFor(() => hasLog(app, "Best matches metadata settled"));
  assert.match(app.currentPage.innerHTML, /class="sa-recent-item"/);
  app.recentClear.onclick();
  await waitFor(() => !app.currentPage?.innerHTML.includes('class="sa-recent-item"'));
  assert.equal(storage.get("soundalike:history:v1"), undefined);
  assert.match(app.currentPage.innerHTML, /class="sa-panel sa-view-best"/, "the open search stays");
});
