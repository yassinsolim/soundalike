import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { storeInboxFile } from "../tools/inbox-file.js";

async function scratch() {
  return mkdtemp(join(tmpdir(), "inbox-file-"));
}

test("a new record is stored and reported as downloaded", async () => {
  const dir = await scratch();
  try {
    const destination = join(dir, "record.json");
    assert.equal(await storeInboxFile(destination, Buffer.from("v1"), "conflict"), "downloaded");
    assert.equal((await readFile(destination)).toString(), "v1");
    assert.equal(await storeInboxFile(destination, Buffer.from("v1"), "conflict"), "existing");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("identical bytes are reported as existing without a rewrite", async () => {
  const dir = await scratch();
  try {
    const destination = join(dir, "record.json");
    await storeInboxFile(destination, Buffer.from("payload"));
    assert.equal(await storeInboxFile(destination, Buffer.from("payload"), "conflict"), "existing");
    assert.equal((await readFile(destination)).toString(), "payload");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a longer partial record left by an interrupted sync is replaced", async () => {
  const dir = await scratch();
  try {
    const destination = join(dir, "record.json");
    // The start of the record already on disk (torn write).
    await storeInboxFile(destination, Buffer.from("payload-v2-but-longer"), "conflict");
    const full = await readFile(destination);
    const torn = full.subarray(0, full.length - 6);
    await rm(destination);
    await storeInboxFile(destination, torn, "conflict");
    assert.equal(await storeInboxFile(destination, full, "conflict"), "downloaded");
    assert.ok(full.equals(await readFile(destination)), "torn prefix replaced with full record");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("different bytes of the same length throw the conflict message", async () => {
  const dir = await scratch();
  try {
    const destination = join(dir, "record.json");
    await storeInboxFile(destination, Buffer.from("aaaa"));
    await assert.rejects(
      () => storeInboxFile(destination, Buffer.from("bbbb"), "tampered"),
      /tampered/,
    );
    assert.equal((await readFile(destination)).toString(), "aaaa", "conflict keeps the original");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a truncated conflicting record also throws the conflict message", async () => {
  const dir = await scratch();
  try {
    const destination = join(dir, "record.json");
    await storeInboxFile(destination, Buffer.from("abcdefgh"));
    await assert.rejects(
      () => storeInboxFile(destination, Buffer.from("xyz"), "conflict!"),
      /conflict!/,
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("an unexpected storage error is not swallowed", async () => {
  const dir = await scratch();
  try {
    const destination = join(dir, "no-such-dir", "record.json");
    await assert.rejects(() => storeInboxFile(destination, Buffer.from("v1")));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
