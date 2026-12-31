// The local "match a part" demo page (demo/part-match): answers that arrive
// late must not replace what the user has moved on to.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const html = readFileSync(
  new URL("../../demo/part-match/index.html", import.meta.url),
  "utf8",
);
const script = html.match(/<script>\s*([\s\S]*?)\s*<\/script>/)[1];
const settle = () => new Promise((resolve) => setImmediate(resolve));

class FakeElement {
  constructor() {
    this.children = [];
    this.classList = { add() {}, remove() {}, toggle() {} };
    this.dataset = {};
    this.style = {};
    this.value = "";
    this.width = 100;
    this.height = 50;
    this.text = "";
  }
  get textContent() {
    return this.text + this.children.map((child) => child.textContent).join("");
  }
  set textContent(value) {
    this.children = [];
    this.text = String(value);
  }
  get innerHTML() {
    return this.textContent;
  }
  set innerHTML(value) {
    this.textContent = value;
  }
  appendChild(child) {
    this.children.push(child);
  }
  addEventListener() {}
  querySelector() {
    return new FakeElement();
  }
  querySelectorAll() {
    return [];
  }
  getContext() {
    return {
      clearRect() {},
      fillRect() {},
      fillText() {},
      measureText: () => ({ width: 10 }),
    };
  }
}

/** The page, with every request and decode left pending until the test answers it. */
function loadPage() {
  const elements = new Map();
  const requests = [];
  const played = [];
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, new FakeElement());
    return elements.get(id);
  };
  element("plist").value = "main";
  element("flen").value = "20";
  class AudioContext {
    currentTime = 0;
    // The fake bytes are the decoded buffer already.
    decodeAudioData = async (bytes) => bytes;
    createBufferSource() {
      const node = { connect() {}, stop() {} };
      node.start = () => played.push(node.buffer.name);
      return node;
    }
  }
  const sandbox = vm.createContext({
    AudioContext,
    URL,
    URLSearchParams,
    clearTimeout() {},
    document: {
      createElement: () => new FakeElement(),
      getElementById: element,
      querySelectorAll: () => [],
    },
    fetch: (url) =>
      new Promise((resolve) => requests.push({ url: String(url), resolve })),
    location: { search: "?api=http://engine" },
    requestAnimationFrame() {},
    setTimeout() {},
  });
  vm.runInContext(script, sandbox);
  const request = (part) => {
    const found = requests.filter(({ url }) => url.includes(part)).at(-1);
    assert.ok(found, `no request for ${part}`);
    return found;
  };
  return {
    element,
    played,
    run: (code) => vm.runInContext(code, sandbox),
    sandbox,
    async answer(part, body) {
      request(part).resolve({
        ok: true,
        status: 200,
        json: async () => body,
        arrayBuffer: async () => body,
      });
      await settle();
    },
  };
}

const audio = (name, duration = 30) => ({
  name,
  duration,
  sampleRate: 100,
  getChannelData: () => new Float32Array(duration * 100),
});
const ranking = (title) => ({
  cached: false,
  query: { parts: null },
  results: { main: [{ id: 9, artist: "Artist", title, match: 90 }] },
  timings_ms: { total: 5 },
});

test("a slow preview does not replace the song opened after it", async () => {
  const page = loadPage();
  page.run('openSong({id: 1, artist: "A", title: "First"})');
  page.run('openSong({id: 2, artist: "B", title: "Second"})');
  await page.answer("/preview?id=2", audio("second"));
  await page.answer("/preview?id=1", audio("first"));
  page.element("pplay").onclick();
  assert.match(page.element("songName").textContent, /Second/);
  assert.deepEqual(page.played, ["second"]);
});

test("late search hits do not replace newer ones or reopen the list", async () => {
  const page = loadPage();
  const hit = (id, title) => ({
    tracks: [{ id, artist: "A", title, has_preview: true, in_catalog: true }],
  });
  page.element("q").value = "old";
  page.run("search()");
  page.element("q").value = "new";
  page.run("search()");
  await page.answer("q=new", hit(2, "New hit"));
  await page.answer("q=old", hit(1, "Old hit"));
  assert.equal(page.element("hits").children.length, 1);

  page.element("q").value = "later";
  page.run("search()");
  page.run('openSong({id: 2, artist: "A", title: "New hit"})');
  await page.answer("q=later", hit(3, "Later hit"));
  assert.equal(page.element("hits").children.length, 0);
});

test("a ranking for a part is dropped once another part is selected", async () => {
  const page = loadPage();
  page.run('openSong({id: 1, artist: "A", title: "Song"})');
  await page.answer("/preview?id=1", audio("song"));
  await page.answer("/similar?id=1&k=20", ranking("Whole"));
  page.element("pgo").onclick();
  page.run("pview.span = [0, 10]; pview.onChange(pview.span)");
  await page.answer("part=10-20", ranking("Wrong part"));
  assert.match(page.element("partTitle").textContent, /0 s – 10 s/);
  assert.equal(page.run("part"), null);

  page.element("pgo").onclick();
  await page.answer("part=0-10", ranking("Right part"));
  assert.equal(page.run("part.results.main[0].title"), "Right part");
});

test("a slow file does not replace the file opened after it", async () => {
  const page = loadPage();
  let finishFirst;
  page.sandbox.first = {
    name: "first.wav",
    arrayBuffer: () => new Promise((resolve) => (finishFirst = resolve)),
  };
  page.sandbox.second = {
    name: "second.wav",
    arrayBuffer: async () => audio("second"),
  };
  page.run("openFile(first)");
  page.run("openFile(second)");
  await settle();
  finishFirst(audio("first"));
  await settle();
  page.element("fplay").onclick();
  assert.equal(page.element("fileName").textContent, "second.wav");
  assert.deepEqual(page.played, ["second"]);
});
