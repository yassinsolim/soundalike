import assert from "node:assert/strict";
import test from "node:test";

import {
  clientKey,
  createSlidingWindow,
  createWriteLimiter,
  RateLimitError,
} from "../server/rate-limit.js";

const HOUR = 60 * 60 * 1000;
const NOON = Date.UTC(2026, 11, 20, 12);

const from = (address, remoteAddress) => ({
  headers: address === undefined ? {} : { "cf-connecting-ip": address },
  socket: { remoteAddress },
});

test("one key covers an IPv6 /64 and every spelling of an address", () => {
  const key = clientKey(from("2001:db8:1:2::1"));
  assert.equal(clientKey(from("2001:0DB8:0001:0002:ffff:1:2:3")), key);
  assert.notEqual(clientKey(from("2001:db8:1:3::1")), key);
  assert.equal(clientKey(from("::ffff:203.0.113.9")), clientKey(from("203.0.113.9")));
  assert.notEqual(clientKey(from("203.0.113.9")), clientKey(from("203.0.113.10")));
});

test("a client header that is not an address falls back to the connection", () => {
  for (const forged of [undefined, "", "random-1", "1.2.3.4, 5.6.7.8", "999.1.1.1"]) {
    assert.equal(clientKey(from(forged, "::ffff:10.0.0.7")), "10.0.0.7");
  }
  assert.equal(clientKey({ headers: { "CF-Connecting-IP": "x" } }), "unknown");
});

test("the window slides, says when to retry, and gives released slots back", () => {
  const take = createSlidingWindow({ limit: 2, windowMs: HOUR });
  assert.ok(take("a", 0).release);
  const second = take("a", 1000);
  assert.equal(take("a", 2000).retryAfterMs, HOUR - 2000);
  assert.ok(take("b", 2000).release);
  second.release();
  assert.ok(take("a", 3000).release);
  assert.equal(take("a", HOUR - 1).release, undefined);
  assert.ok(take("a", HOUR).release);
});

test("the key table stays bounded and forgets the least recently used key", () => {
  const take = createSlidingWindow({ limit: 1, windowMs: HOUR, maxKeys: 2 });
  take("a", 0);
  take("b", 1);
  assert.equal(take("a", 2).release, undefined);
  take("c", 3); // evicts b, not the busier a
  assert.equal(take("a", 4).release, undefined);
  assert.ok(take("b", 5).release);
});

test("the daily limit holds across networks, a restart, and parallel writes", async () => {
  const counted = [];
  const reserve = createWriteLimiter({
    perHour: 5,
    perDay: 10,
    countDay: async (date) => {
      counted.push(date);
      return date === "2026-12-20" ? 7 : 0;
    },
  });
  const settled = await Promise.allSettled(
    Array.from({ length: 6 }, (_, i) => reserve(from(`198.51.100.${i}`), NOON)),
  );
  assert.equal(settled.filter((item) => item.status === "fulfilled").length, 3);
  const refused = settled.find((item) => item.status === "rejected").reason;
  assert.ok(refused instanceof RateLimitError);
  assert.equal(refused.retryAfter, 12 * 60 * 60);
  assert.deepEqual(counted, ["2026-12-20"]);

  settled[0].value.release();
  await reserve(from("198.51.100.9"), NOON);
  await assert.rejects(reserve(from("198.51.100.10"), NOON), RateLimitError);
  await reserve(from("198.51.100.10"), NOON + 12 * HOUR);
  assert.deepEqual(counted, ["2026-12-20", "2026-12-21"]);
});

test("a failed count is retried and does not use up the client's limit", async () => {
  let offline = true;
  const reserve = createWriteLimiter({
    perHour: 1,
    perDay: 10,
    countDay: async () => {
      if (offline) throw new Error("offline");
      return 0;
    },
  });
  await assert.rejects(reserve(from("203.0.113.9"), NOON), /offline/);
  offline = false;
  await reserve(from("203.0.113.9"), NOON);
});
