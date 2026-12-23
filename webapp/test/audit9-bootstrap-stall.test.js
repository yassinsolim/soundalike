import assert from "node:assert/strict";
import { createHash, generateKeyPairSync, sign, webcrypto } from "node:crypto";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

// A server that sends its headers and then goes quiet must cost the listener a
// few seconds, not the whole extension.

const signingKey = generateKeyPairSync("ed25519");
const publicSpki = signingKey.publicKey
  .export({ type: "spki", format: "der" })
  .toString("base64");
const source = fs.readFileSync(
  new URL("../../integrations/spicetify/bootstrap.js", import.meta.url),
  "utf8",
)
  .replace(/(PUBLIC_KEY_SPKI_BASE64\s*=\s*)"[^"]+"/, `$1"${publicSpki}"`)
  .replace("const MANIFEST_TIMEOUT_MS = 5000;", "const MANIFEST_TIMEOUT_MS = 50;")
  .replace("const RUNTIME_TIMEOUT_MS = 10000;", "const RUNTIME_TIMEOUT_MS = 50;");
const manifestUrl =
  "https://raw.githubusercontent.com/yassinsolim/soundalike/main/integrations/spicetify/releases/stable-2.json";
const storageKey = "soundalike:marketplace-runtime-lkg:v2";

function runtime(body, commit, version) {
  const hash = createHash("sha256").update(body).digest();
  return {
    version,
    url: `https://raw.githubusercontent.com/yassinsolim/soundalike/${commit}/integrations/spicetify/soundalike.js`,
    sha256: hash.toString("hex"),
    sri: `sha256-${hash.toString("base64")}`,
  };
}

const lastGoodBody = "last known good";
const lastGood = runtime(lastGoodBody, "b".repeat(40), "2.0.0");
const updateBody = "newer runtime";
const update = runtime(updateBody, "a".repeat(40), "3.0.0");

function canonicalJson(value) {
  if (value && typeof value === "object") {
    return `{${Object.keys(value).sort().map(
      (key) => `${JSON.stringify(key)}:${canonicalJson(value[key])}`,
    ).join(",")}}`;
  }
  return JSON.stringify(value);
}

function signedManifest() {
  const payload = { schema: 1, channel: "stable", sequence: 3, runtime: update };
  return JSON.stringify({
    payload,
    signature: sign(null, Buffer.from(canonicalJson(payload)), signingKey.privateKey)
      .toString("base64"),
  });
}

/** The runtime that is started when [stalledUrl] sends headers but never a body. */
async function startedRuntime(stalledUrl) {
  const bodies = new Map([
    [manifestUrl, signedManifest()],
    [update.url, updateBody],
    [lastGood.url, lastGoodBody],
  ]);
  const scripts = [];
  const context = vm.createContext({
    AbortController,
    TextEncoder,
    Uint8Array,
    atob,
    btoa,
    clearTimeout,
    console: { error() {}, warn() {} },
    crypto: webcrypto,
    document: {
      head: {
        appendChild(script) {
          scripts.push(script.src);
          queueMicrotask(() => script.onload());
        },
      },
      createElement: () => ({ remove() {} }),
    },
    async fetch(url, { signal }) {
      const read = async () => {
        if (url === stalledUrl) {
          await new Promise((_resolve, reject) => {
            signal.addEventListener("abort", () => reject(signal.reason));
          });
        }
        return Buffer.from(bodies.get(url));
      };
      return {
        ok: true,
        status: 200,
        url,
        text: async () => (await read()).toString("utf8"),
        arrayBuffer: async () => Uint8Array.from(await read()).buffer,
      };
    },
    localStorage: {
      getItem: (key) =>
        key === storageKey ? JSON.stringify({ sequence: 2, runtime: lastGood }) : null,
      setItem() {},
    },
    setTimeout,
  });
  context.window = context;
  vm.runInContext(source, context);
  let guard;
  await Promise.race([
    context.__soundalikeBootstrapPromiseV3,
    new Promise((resolve) => { guard = setTimeout(resolve, 2000); }),
  ]);
  clearTimeout(guard);
  return scripts;
}

const cdn = (commit) =>
  `https://cdn.jsdelivr.net/gh/yassinsolim/soundalike@${commit}/integrations/spicetify/soundalike.js`;

test("the signed update starts when nothing stalls", async () => {
  assert.deepEqual(await startedRuntime(null), [cdn("a".repeat(40))]);
});

test("a manifest whose body stalls falls back to the last known good runtime", async () => {
  assert.deepEqual(await startedRuntime(manifestUrl), [cdn("b".repeat(40))]);
});

test("a runtime whose body stalls falls back to the last known good runtime", async () => {
  assert.deepEqual(await startedRuntime(update.url), [cdn("b".repeat(40))]);
});
