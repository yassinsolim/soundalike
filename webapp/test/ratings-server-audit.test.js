import assert from "node:assert/strict";
import test from "node:test";

import { createDispatchHandler } from "../api/ratings.js";

function fakeResponse() {
  const headers = {};
  return {
    headers,
    statusCode: 0,
    body: undefined,
    ended: false,
    setHeader(name, value) {
      headers[name] = value;
    },
    end(value) {
      this.body = value;
      this.ended = true;
    },
  };
}

function fakeRequest(handler, method = "GET") {
  return {
    method,
    url: `/api/ratings?__soundalike_handler=${encodeURIComponent(handler)}`,
    headers: {
      origin: "https://soundalike.yassin.app",
      host: "soundalike.yassin.app",
    },
  };
}

test("dispatch falls back to the legacy handler for inherited object keys", async () => {
  // "__proto__", "constructor" and "toString" are not loader names. A query
  // string carrying them must reach the legacy ratings handler (which, for an
  // unauthenticated GET, answers 405) instead of crashing the function.
  const legacyCalls = [];
  const handler = createDispatchHandler(async (request, response) => {
    legacyCalls.push(request.url);
    response.statusCode = 405;
    response.end("{}");
  });
  for (const route of ["__proto__", "constructor", "toString", "valueOf"]) {
    const response = fakeResponse();
    await handler(fakeRequest(route), response);
    assert.equal(response.statusCode, 405, `route ${route} reached legacy`);
  }
  assert.equal(legacyCalls.length, 4);
});

test("dispatch still routes unknown names to legacy and known names to loaders", async () => {
  const loaders = {
    "test-route": async () => async (_request, response) => {
      response.statusCode = 204;
      response.end("");
    },
  };
  const handler = createDispatchHandler(
    async (_request, response) => {
      response.statusCode = 405;
      response.end("{}");
    },
    loaders,
  );
  const known = fakeResponse();
  await handler(fakeRequest("test-route"), known);
  assert.equal(known.statusCode, 204);
  const unknown = fakeResponse();
  await handler(fakeRequest("no-such-route"), unknown);
  assert.equal(unknown.statusCode, 405);
  const missing = fakeResponse();
  await handler(
    {
      method: "GET",
      url: "/api/ratings",
      headers: {
        origin: "https://soundalike.yassin.app",
        host: "soundalike.yassin.app",
      },
    },
    missing,
  );
  assert.equal(missing.statusCode, 405);
});
