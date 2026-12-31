import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Readable } from "node:stream";
import test from "node:test";

import { createFeedbackHandler } from "../server/spicetify-feedback.js";
import { createDiskStorage } from "../server/storage.js";

const NOON = Date.UTC(2026, 11, 20, 12);
const INDEX = "spicetify-feedback/digest-input-v1/2026-12-20/";

function payload(number) {
  return {
    schema_version: 1,
    survey_version: "spicetify-match-feedback-v1",
    install_nonce: number.toString(16).padStart(32, "0"),
    session_nonce: "2".repeat(32),
    seed: { title: "Blinding Lights", artist: "The Weeknd" },
    displayed_results: [{ position: 1, title: "Midnight City", artist: "M83" }],
    method: "unknown",
    index_version: "index-1",
    api_version: "4",
    language_policy: "spotify-lyrics-strict-v2",
    selection_policy: "top-20-strict-language-related-artist-v1",
    source: "hosted",
    selection: "good",
    reasons: [],
    note: "",
  };
}

// The real disk storage, with switches the tests need on top.
async function setup(t, { stored = 0, sendDiscord = async () => true } = {}) {
  const root = await mkdtemp(join(tmpdir(), "feedback-limit-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const disk = createDiskStorage(root);
  const state = { time: NOON, failPut: false, lists: 0 };
  const storage = {
    ...disk,
    put: (...args) => {
      if (state.failPut) throw new Error("offline");
      return disk.put(...args);
    },
    // Records of an earlier process, in pages like the disk storage's.
    list: async ({ prefix, limit, cursor }) => {
      state.lists += 1;
      const total = prefix === INDEX ? stored : 0;
      const start = Number(cursor ?? 0);
      const end = Math.min(start + limit, total);
      return {
        blobs: Array.from({ length: end - start }, (_, i) => ({ pathname: `${prefix}${start + i}` })),
        hasMore: end < total,
        cursor: end < total ? String(end) : undefined,
      };
    },
  };
  const handler = createFeedbackHandler(storage, {
    now: () => state.time,
    sendDiscord,
    logger: { error() {} },
  });
  async function send(body, address) {
    const request = Readable.from([Buffer.from(typeof body === "string" ? body : JSON.stringify(body))]);
    request.method = "POST";
    request.headers = { "content-type": "application/json", "cf-connecting-ip": address };
    const response = {
      headers: {},
      setHeader(name, value) {
        this.headers[name] = value;
      },
      end(text) {
        this.body = JSON.parse(text);
      },
    };
    await handler(request, response);
    return response;
  }
  return { send, state };
}

test("one network can add ten ratings an hour; others are not affected", async (t) => {
  const { send, state } = await setup(t);
  for (let i = 0; i < 10; i += 1) {
    assert.equal((await send(payload(i), `2001:db8:1:2::${i + 1}`)).statusCode, 200);
  }
  const refused = await send(payload(10), "2001:db8:1:2:ffff::1");
  assert.equal(refused.statusCode, 429);
  assert.deepEqual(refused.body, { error: "too many requests" });
  assert.equal(refused.headers["Retry-After"], "3600");
  // The extension runs on another origin and must be able to read the answer.
  assert.equal(refused.headers["Access-Control-Allow-Origin"], "*");
  assert.equal((await send(payload(10), "2001:db8:1:3::1")).statusCode, 200);
  state.time += 60 * 60 * 1000;
  assert.equal((await send(payload(11), "2001:db8:1:2::1")).statusCode, 200);
});

test("retries, invalid requests, and failed writes do not count", async (t) => {
  const { send, state } = await setup(t);
  const address = "203.0.113.9";
  for (let i = 0; i < 12; i += 1) {
    assert.equal((await send(payload(0), address)).statusCode, 200);
    assert.equal((await send("{}", address)).statusCode, 400);
  }
  state.failPut = true;
  for (let i = 0; i < 12; i += 1) {
    assert.equal((await send(payload(100 + i), address)).statusCode, 503);
  }
  state.failPut = false;
  for (let i = 1; i < 10; i += 1) {
    assert.equal((await send(payload(i), address)).statusCode, 200);
  }
  assert.equal((await send(payload(10), address)).statusCode, 429);
  // A rating that is already stored is still acknowledged at the limit.
  assert.equal((await send(payload(3), address)).statusCode, 200);
});

test("the daily limit counts records stored before a restart", async (t) => {
  const { send, state } = await setup(t, { stored: 1998 });
  assert.equal((await send(payload(1), "203.0.113.1")).statusCode, 200);
  assert.equal((await send(payload(2), "203.0.113.2")).statusCode, 200);
  const refused = await send(payload(3), "203.0.113.3");
  assert.equal(refused.statusCode, 429);
  assert.equal(refused.headers["Retry-After"], String(12 * 60 * 60));
  assert.equal(state.lists, 2); // two pages, once a day
  state.time += 12 * 60 * 60 * 1000;
  assert.equal((await send(payload(3), "203.0.113.3")).statusCode, 200);
});

test("a flood of ratings sends at most thirty Discord messages an hour", async (t) => {
  let messages = 0;
  const { send, state } = await setup(t, {
    sendDiscord: async () => {
      messages += 1;
    },
  });
  for (let i = 0; i < 35; i += 1) {
    assert.equal((await send(payload(i), `203.0.113.${i}`)).statusCode, 200);
  }
  assert.equal(messages, 30);
  state.time += 60 * 60 * 1000;
  await send(payload(35), "203.0.113.35");
  assert.equal(messages, 31);
});
