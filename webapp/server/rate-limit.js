import { isIP } from "node:net";

const HOUR_MS = 60 * 60 * 1000;
const DAY_MS = 24 * HOUR_MS;
const MAX_CLIENTS = 10_000;

function headerValue(request, name) {
  if (typeof request.headers?.get === "function") {
    return request.headers.get(name) ?? undefined;
  }
  return Object.entries(request.headers ?? {}).find(
    ([key]) => key.toLowerCase() === name,
  )?.[1];
}

function networkOf(value) {
  const address = typeof value === "string" ? value.trim().split("%")[0] : "";
  const version = isIP(address);
  if (version === 4) return address;
  if (version !== 6) return null;
  // The URL parser writes every spelling of an address in one compressed form.
  const [head, tail] = new URL(`http://[${address}]/`).hostname
    .slice(1, -1)
    .split("::");
  const left = head ? head.split(":") : [];
  const right = tail ? tail.split(":") : [];
  const groups = [
    ...left,
    ...Array(8 - left.length - right.length).fill("0"),
    ...right,
  ];
  if (groups.slice(0, 6).join(":") === "0:0:0:0:0:ffff") {
    return groups
      .slice(6)
      .flatMap((group) => {
        const bits = Number.parseInt(group, 16);
        return [bits >> 8, bits & 255];
      })
      .join(".");
  }
  return `${groups.slice(0, 4).join(":")}::/64`;
}

// One key per network: an IPv6 customer holds at least a /64, so limiting
// single addresses would not limit anyone. The app is reached through
// Cloudflare, which sets CF-Connecting-IP; a value that is not an address is
// ignored.
export function clientKey(request) {
  return (
    networkOf(headerValue(request, "cf-connecting-ip")) ??
    networkOf(request.socket?.remoteAddress) ??
    "unknown"
  );
}

// At most `limit` takes per key in any `windowMs`. take() returns
// {release} when admitted, else {retryAfterMs}.
export function createSlidingWindow({ limit, windowMs, maxKeys = MAX_CLIENTS }) {
  const taken = new Map();
  return function take(key, now) {
    const times = (taken.get(key) ?? []).filter((time) => now - time < windowMs);
    // Re-inserting keeps the map in order of use, so the first key is the
    // one to forget when it is full.
    taken.delete(key);
    taken.set(key, times);
    if (taken.size > maxKeys) taken.delete(taken.keys().next().value);
    if (times.length >= limit) {
      return { retryAfterMs: times[0] + windowMs - now };
    }
    times.push(now);
    return {
      release() {
        // take() replaces the array when it prunes, so look it up again.
        const current = taken.get(key);
        const index = current ? current.lastIndexOf(now) : -1;
        if (index !== -1) current.splice(index, 1);
      },
    };
  };
}

export class RateLimitError extends Error {
  constructor(retryAfterMs) {
    super("too many requests");
    this.retryAfter = Math.max(1, Math.ceil(retryAfterMs / 1000));
  }
}

// Limits new records per network and hour, and for everyone per UTC day.
// reserve() returns {release} for a write that fails, or throws RateLimitError.
// `countDay(date)` reports what is already stored for a date, so a restart
// does not reopen the daily limit; without it the count starts at zero.
export function createWriteLimiter({ perHour, perDay, countDay }) {
  const takeClient = createSlidingWindow({ limit: perHour, windowMs: HOUR_MS });
  let day = null;

  async function openDay(date) {
    if (day?.date !== date) {
      const opened = { date, count: 0 };
      opened.ready = (async () => {
        if (countDay) opened.count = await countDay(date);
      })();
      day = opened;
    }
    const current = day;
    try {
      await current.ready;
    } catch (error) {
      if (day === current) day = null;
      throw error;
    }
    return current;
  }

  return async function reserve(request, now) {
    const client = takeClient(clientKey(request), now);
    if (!client.release) {
      throw new RateLimitError(client.retryAfterMs);
    }
    let current;
    try {
      current = await openDay(new Date(now).toISOString().slice(0, 10));
    } catch (error) {
      client.release();
      throw error;
    }
    if (current.count >= perDay) {
      client.release();
      throw new RateLimitError(DAY_MS - (now % DAY_MS));
    }
    current.count += 1;
    return {
      release() {
        client.release();
        current.count -= 1;
      },
    };
  };
}

// A study keeps at most this many new submissions; a rater sends a handful.
export function createStudyLimiter() {
  return createWriteLimiter({ perHour: 20, perDay: 200 });
}
