import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Readable } from "node:stream";
import test from "node:test";

import { canonical } from "../api/ratings.js";
import { FEEDBACK_BLOB_PREFIX, validateFeedbackPayload } from "../server/spicetify-feedback.js";
import { downloadSpicetifyFeedback } from "../tools/spicetify-feedback-inbox.js";

const payload = validateFeedbackPayload({
  schema_version: 1,
  survey_version: "spicetify-match-feedback-v1",
  install_nonce: "1".repeat(32),
  session_nonce: "2".repeat(32),
  seed: { title: "Blinding Lights", artist: "The Weeknd" },
  displayed_results: [{ position: 1, title: "Midnight City", artist: "M83" }],
  method: "dual_sonic64_guardrail",
  index_version: "index-2026.07.11-dual-sonic64",
  api_version: "4",
  language_policy: "spotify-lyrics-strict-v2",
  selection_policy: "top-20-strict-language-related-artist-v1",
  source: "hosted",
  selection: "mixed",
  reasons: ["tempo"],
  note: "Close.",
});
const digest = createHash("sha256").update(canonical(payload), "utf8").digest("hex");
const record = Buffer.from(
  `${canonical({
    ...payload,
    canonical_payload_sha256: digest,
    received_at: "2026-09-01T00:00:00.000Z",
  })}\n`,
);
const pathname = `${FEEDBACK_BLOB_PREFIX}${digest}.json`;
const storage = {
  list: async () => ({ blobs: [{ pathname, size: record.length }], hasMore: false }),
  get: async () => ({
    statusCode: 200,
    stream: Readable.from([record]),
    blob: { pathname, size: record.length, contentType: "application/json" },
  }),
};

async function inbox(run) {
  const directory = await mkdtemp(join(tmpdir(), "soundalike-phase8-inbox-"));
  try {
    await run(directory, join(directory, `${digest}.json`));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

for (const kept of [0, 100]) {
  test(`a sync stopped after ${kept} bytes of a record is completed by the next sync`, () =>
    inbox(async (directory, file) => {
      await writeFile(file, record.subarray(0, kept));
      const first = await downloadSpicetifyFeedback(directory, storage);
      assert.equal(first.downloaded, 1);
      assert.equal((await readFile(file)).equals(record), true);
      assert.deepEqual(await readdir(directory), [`${digest}.json`]);
      const second = await downloadSpicetifyFeedback(directory, storage);
      assert.deepEqual([second.downloaded, second.existing], [0, 1]);
    }));
}

test("a local record that was changed is still refused and left alone", () =>
  inbox(async (directory, file) => {
    for (const changed of [
      Buffer.concat([record, Buffer.from("x")]),
      Buffer.from("x"),
    ]) {
      await writeFile(file, changed);
      await assert.rejects(downloadSpicetifyFeedback(directory, storage), /integrity/);
      assert.equal((await readFile(file)).equals(changed), true);
    }
  }));
