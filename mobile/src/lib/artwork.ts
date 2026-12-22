import { fetchWithTimeout } from "./api";
import { RESOLVE_TIMEOUT_MS } from "./config";

const cache = new Map<number, string | null>();
const nameCache = new Map<string, string | null>();
const MAX_CACHE = 400;
const DEEZER_NOT_FOUND = 800;

type DeezerAlbum = { album?: { cover_medium?: unknown } };
type DeezerReply = DeezerAlbum & {
  data?: DeezerAlbum[];
  error?: { code?: number; message?: string };
};

/** Deezer reports a used-up quota as HTTP 200 with an `error` body. */
function fetchDeezer(path: string): Promise<DeezerReply> {
  return fetchWithTimeout(
    `https://api.deezer.com/${path}`,
    RESOLVE_TIMEOUT_MS,
    async (response) => {
      if (!response.ok) throw new Error(String(response.status));
      const payload: DeezerReply = await response.json();
      if (payload?.error && payload.error.code !== DEEZER_NOT_FOUND) {
        throw new Error(String(payload.error.message ?? "Deezer error"));
      }
      return payload;
    }
  );
}

/**
 * Cover art from Deezer's public catalog, matched by the same track ids the
 * recommender already returns. Purely decorative, so failures stay silent, and
 * they are not cached so the next look tries again.
 */
export async function fetchCover(deezerId: number): Promise<string | null> {
  if (!Number.isFinite(deezerId) || deezerId <= 0) return null;
  if (cache.has(deezerId)) return cache.get(deezerId) ?? null;
  try {
    const payload = await fetchDeezer(`track/${deezerId}`);
    const cover = payload.album?.cover_medium;
    const url = typeof cover === "string" ? cover : null;
    if (cache.size >= MAX_CACHE) cache.clear();
    cache.set(deezerId, url);
    return url;
  } catch {
    return null;
  }
}

/** Cover art for a seed that came from in-app search, matched by name. */
export async function fetchCoverByName(
  title: string,
  artist: string
): Promise<string | null> {
  const query = `track:"${title.replace(/"/g, "")}" artist:"${artist.replace(/"/g, "")}"`;
  const key = `name:${query}`;
  if (nameCache.has(key)) return nameCache.get(key) ?? null;
  try {
    const payload = await fetchDeezer(`search?q=${encodeURIComponent(query)}&limit=1`);
    const cover = payload.data?.[0]?.album?.cover_medium;
    const url = typeof cover === "string" ? cover : null;
    if (nameCache.size >= MAX_CACHE) nameCache.clear();
    nameCache.set(key, url);
    return url;
  } catch {
    return null;
  }
}

/** Resolves covers a few at a time so a full page does not stall the network. */
export async function fetchCovers(
  ids: number[],
  onCover: (id: number, url: string | null) => void,
  concurrency = 4
): Promise<void> {
  const queue = [...ids];
  const workers = Array.from({ length: Math.min(concurrency, queue.length) }, async () => {
    while (queue.length) {
      const id = queue.shift();
      if (id === undefined) return;
      onCover(id, await fetchCover(id));
    }
  });
  await Promise.all(workers);
}
