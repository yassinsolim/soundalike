import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path) => readFileSync(new URL(`../${path}`, import.meta.url), "utf8");

test("the home page reports what its content policy would block", () => {
  const home = JSON.parse(read("site.json")).headers.find((rule) => rule.source === "/");
  const value = home?.headers.find(({ key }) => key === "Content-Security-Policy-Report-Only")?.value;
  assert.ok(value, "no report-only policy for /");
  const policy = Object.fromEntries(
    value.split(";").map((directive) => {
      const [name, ...sources] = directive.trim().split(/\s+/);
      return [name, sources];
    }),
  );
  assert.deepEqual(policy["default-src"], ["'none'"]);
  assert.deepEqual(policy["base-uri"], ["'none'"]);
  assert.deepEqual(policy["frame-ancestors"], ["'none'"]);
  assert.ok(!policy["script-src"].some((source) => /^(\*|https?:|data:|blob:|'unsafe-eval')/.test(source)));
  // The MP3 encoder is WebAssembly.
  assert.ok(policy["script-src"].includes("'wasm-unsafe-eval'"));

  // Every other origin the page's own script calls has to stay allowed.
  const called = new Set(
    [...read("index.html").matchAll(/fetch\(["'`](https:\/\/[^/"'`]+)/g)].map((match) => match[1]),
  );
  assert.ok(called.size > 0);
  for (const origin of called) assert.ok(policy["connect-src"].includes(origin), origin);
});
