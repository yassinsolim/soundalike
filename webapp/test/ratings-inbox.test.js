import assert from "node:assert/strict";
import test from "node:test";
import { createHmac, createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readFileSync } from "node:fs";

import {
  MAX_STORED_BYTES,
  V17_PROTOCOL_SHA256,
  V17_SERVED_LISTS_SHA256,
  canonical,
  createHandler,
  parseStoredRecordBytes,
} from "../api/ratings.js";

import { download } from "../tools/ratings-inbox.js";

const KEY = "a".repeat(64);
const lists = JSON.parse(
  readFileSync(new URL("../evaluate-v1/served-lists.json", import.meta.url), "utf8"),
);
const resultIds = lists.seeds.flatMap((seed) => seed.results.map((r) => r.result_id));

function sign(ratings) {
  const copy = { ...ratings };
  delete copy.integrity_hmac_sha256;
  ratings.integrity_hmac_sha256 = createHmac("sha256", KEY)
    .update(canonical(copy), "utf8")
    .digest("hex");
  return ratings;
}

function submitExport(storage) {
  const res = {
    headers: {},
    setHeader(name, value) {
      this.headers[name] = value;
    },
    status(code) {
      this.statusCode = code;
      return this;
    },
    json(value) {
      this.body = value;
      return this;
    },
  };
  const body = sign({
    schema_version: 17,
    source_kind: "human_listener",
    provider: "hosted_private_submission_evaluator",
    anonymous_rater_id: `anon-${"1".repeat(24)}`,
    session_id: `session-${"2".repeat(24)}`,
    protocol_sha256: V17_PROTOCOL_SHA256,
    served_lists_sha256: V17_SERVED_LISTS_SHA256,
    local_session_key: KEY,
    started_at: "2026-07-14T00:00:00.000Z",
    last_activity_at: "2026-07-14T00:00:01.000Z",
    migration: {
      from_schema_version: 16,
      from_provider: "hosted_client_only_evaluator",
      from_protocol_sha256:
        "c94ce615c68cde595b4e48ac5010297d76bedbed52948b10d315a39286117727",
      from_served_lists_sha256:
        "809b98ae4314b396ffb33f7349fee72c94e1a80a33d84b1661ab83166a52b9e9",
      migrated_at: "2026-07-14T00:00:00.500Z",
    },
    result_ratings: {
      [resultIds[0]]: {
        similarity: "very_similar",
        score_0_10: 9,
        junk_or_version: false,
        rated_at: "2026-07-14T00:00:01.000Z",
        interaction_ms: 1000,
      },
    },
    list_ratings: {},
    exported_at: "2026-07-14T00:00:02.000Z",
    duration_ms: 2000,
    integrity_notice:
      "Local-key HMAC provides integrity, not identity or authenticity; the key is included in this export.",
  });
  return createHandler(storage)(
    {
      method: "POST",
      headers: {
        origin: "https://soundalike.yassin.app",
        host: "soundalike.yassin.app",
        "content-type": "application/json",
        "content-length": String(JSON.stringify({ consent: true, ratings: body }).length),
      },
      body: { consent: true, ratings: body },
    },
    res,
  );
}

class MemoryStorage {
  constructor() {
    this.objects = new Map();
  }

  async head(pathname) {
    if (!this.objects.has(pathname)) {
      const error = new Error("missing");
      error.name = "ObjectNotFoundError";
      throw error;
    }
    return { pathname };
  }

  async put(pathname, body, options) {
    this.objects.set(pathname, body);
    return { pathname, url: "private-url-must-not-escape" };
  }

  async list({ prefix, limit, cursor }) {
    const all = [...this.objects.keys()].filter((key) => key.startsWith(prefix));
    const start = cursor ? Number(cursor) : 0;
    const slice = all.slice(start, start + limit);
    const hasMore = start + slice.length < all.length;
    return {
      blobs: slice.map((pathname) => ({
        pathname,
        size: Buffer.byteLength(this.objects.get(pathname)),
        contentType: "application/json",
      })),
      hasMore,
      cursor: hasMore ? String(start + slice.length) : undefined,
    };
  }

  async get(pathname, _options) {
    const body = this.objects.get(pathname);
    if (!body) throw new Error("missing");
    const chunks = typeof body === "string" ? [body] : [Buffer.from(body)];
    let index = 0;
    return {
      statusCode: 200,
      blob: {
        pathname,
        size: Buffer.byteLength(body),
        contentType: "application/json",
      },
      stream: {
        [Symbol.asyncIterator]() {
          return {
            next() {
              return index < chunks.length
                ? { value: chunks[index++], done: false }
                : { value: undefined, done: true };
            },
          };
        },
      },
    };
  }
}

test("download stores every stored record under its session and verifies it", async () => {
  const storage = new MemoryStorage();
  const res = await submitExport(storage);
  assert.equal(res.statusCode, 200);
  const dir = await mkdtemp(join(tmpdir(), "inbox-sync-"));
  try {
    const result = await download(dir, {
      get: (pathname, options) => storage.get(pathname, options),
      list: (query) => storage.list(query),
    });
    assert.equal(result.downloaded, 1);
    assert.equal(result.existing, 0);
    const sessionId = `session-${"2".repeat(24)}`;
    const digest = res.body.receipt_sha256;
    const storedPath = join(dir, sessionId, `${digest}.json`);
    const bytes = await readFile(storedPath);
    assert.doesNotThrow(() =>
      parseStoredRecordBytes(bytes, `human-ratings/v17/${sessionId}/${digest}.json`),
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a second sync reports the same records as existing", async () => {
  const storage = new MemoryStorage();
  await submitExport(storage);
  const dir = await mkdtemp(join(tmpdir(), "inbox-sync-"));
  try {
    await download(dir, { get: storage.get.bind(storage), list: storage.list.bind(storage) });
    const again = await download(dir, {
      get: storage.get.bind(storage),
      list: storage.list.bind(storage),
    });
    assert.equal(again.existing, 1);
    assert.equal(again.downloaded, 0);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a page without a boolean hasMore flag is refused", async () => {
  const storage = new MemoryStorage();
  await submitExport(storage);
  await assert.rejects(
    () =>
      download("/tmp/anywhere", {
        get: storage.get.bind(storage),
        list: async () => ({ blobs: [], hasMore: 1, cursor: undefined }),
      }),
    /invalid page/,
  );
});

test("a record whose canonical bytes changed mid-download is refused", async () => {
  const storage = new MemoryStorage();
  await submitExport(storage);
  const realGet = storage.get.bind(storage);
  await assert.rejects(
    () =>
      download("/tmp/anywhere", {
        get: async (pathname, options) => {
          const result = await realGet(pathname, options);
          result.blob = { ...result.blob, size: result.blob.size + 1 };
          return result;
        },
        list: storage.list.bind(storage),
      }),
    /could not be downloaded/,
  );
});
