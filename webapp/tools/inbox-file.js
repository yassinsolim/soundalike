import { open, readFile, rm } from "node:fs/promises";

/**
 * Stores one validated inbox record and never changes a complete one. Returns "downloaded" for a
 * new file and "existing" when the same bytes are already there; other bytes throw `conflict`.
 *
 * A sync that is stopped or runs out of disk space mid-write leaves the start of the record behind.
 * Such a file is replaced, because it would otherwise fail every later sync as tampered with.
 */
export async function storeInboxFile(destination, bytes, conflict) {
  try {
    await create(destination, bytes);
    return "downloaded";
  } catch (error) {
    if (error?.code !== "EEXIST") throw error;
  }
  const local = await readFile(destination);
  if (local.equals(bytes)) return "existing";
  if (local.length > bytes.length || !local.equals(bytes.subarray(0, local.length))) {
    throw new Error(conflict);
  }
  await rm(destination);
  await create(destination, bytes);
  return "downloaded";
}

async function create(destination, bytes) {
  const file = await open(destination, "wx", 0o600);
  try {
    await file.writeFile(bytes);
  } catch (error) {
    await file.close();
    await rm(destination, { force: true });
    throw error;
  }
  await file.close();
}
