# Part-fetch: any part of any song, for clients that cannot send audio

`GET /api/anysong/part?id=<Deezer track id>&start=<s>&end=<s>[&k=&dedupe=&lang=&scene=]`

The website can cut a clip from a file or a shared tab. The Spotify extension and the phone apps cannot read the
audio of the song they play, so for them the server fetches it: it finds a recording of the Deezer track (the
music library first, YouTube second), checks that it is the catalog's own recording (the 30 s preview must be
found in it, correlation of at least 0.5, `fetch.verified: true`). When no hit verifies, the first YouTube hit of
the right length (within 2 s) whose title names no other version (live, cover, remix, karaoke...) is used and the
answer says `fetch.verified: false`: Deezer's master of a song is often not the one on YouTube (Plastic Love: every
upload scored 0.03 to 0.1), and the clients mark it "unverified recording". With no such hit: 404. It cuts seconds `start` to `end` (10 to 30 s, on the
whole song's timeline), gives the cut the catalog's encode (LAME MP3, 128 kbit/s, both channels, 44.1 kHz; the
sound model hears it, see `ENCODE_REPORT.md` in the anysong-lab: rank 1 at 22 % without it, 97 % with it) and
sends it to the engine's `POST /api/anysong/excerpt` with the track as its seed. The engine's answer comes back
unchanged with one more key, `fetch` (`source`, `verification`, `prepared_s`, `engine_s`). A client names only a
Deezer id and two times: the service builds every search and every URL itself.

Measured on a PC against the live engine (2026-12-09): a song in the music library 4.3 to 5.7 s (1.6 s to prepare
the clip the first time, 0.5 s for later parts of the same song, 3.5 s in the engine); a song only on YouTube
8.0 to 8.6 s (4.3 to 4.8 s to find, download, verify and cut).

## Limits

- 6 parts a minute for one listener (an IPv6 listener is their /64 network; burst of 2), 2 clips prepared at once
  (503 when busy), at most 40 new recordings fetched an hour, 10 of them for one listener (429), a recording of at
  most 20 minutes and 300 MB, a whole recording kept for an hour. Listeners who ask for the same new recording at
  once share one download.
- One engine slot at a time: the engine takes one clip at once, so a busy engine answers 503.
- Copyright and the terms of the sources are the owner's decision (YouTube downloads need yt-dlp, which breaks
  from time to time and is updated with `pip install -U yt-dlp`).
- Deployed on the library host; ffmpeg 7.1 needs the exact-length trim in `encode_part`.

## Run (next to the library)

```
apt install ffmpeg python3-venv
python3 -m venv /opt/soundalike-part-fetch/venv
/opt/soundalike-part-fetch/venv/bin/pip install -r requirements.txt
```

Files in `/opt/soundalike-part-fetch/`: `partfetch.py`, `server.py`. `soundalike-part-fetch.service` runs it as an
unprivileged user with a cache in `/var/cache/soundalike-part-fetch`. The library's account is read from
`/etc/soundalike/part-fetch.env` (root-only):

```
NAVIDROME_URL=http://127.0.0.1:4533
NAVIDROME_USER=soundalike-pilot
PART_FETCH_HOST=<this host's LAN address>
PART_FETCH_ENGINE=http://<engine host>:8790
```

The password is a separate root-only file, `/etc/soundalike/part-fetch.navidrome-password`; the unit passes it with
`LoadCredential` because the service user cannot read root-only files itself. `--cors-origin "*"` lets the Spotify
extension (a page on Spotify's origin) call the service; the answers are not cached (`no-store`).

The service listens on the LAN address of its host (port 8791); the host's firewall must allow that port from the
web proxy only, and the engine host's firewall must admit this host on the engine's port (the service calls the
engine directly). The proxy routes `/api/anysong/part` to it, with
`--client-ip-header CF-Connecting-IP` so the limits are per listener, and no `request_buffers` (the request has no
body). Cloudflare waits up to 100 s; a part takes under 10 s.

Limits worth knowing: recordings are limited to 20 minutes because verification holds the whole recording in memory
at 8 kHz (about 0.5 GB at the limit; the unit allows 2 GiB). Answers say `"source": "library"` or `"youtube"` and
never name a library song. yt-dlp without a JavaScript runtime works but logs a deprecation warning; Deno 2.3+ with
`yt-dlp[default]` is the supported setup. Without yt-dlp installed, a song that is not in the library answers 500.

Check: `curl http://<host>:8791/healthz`, then
`curl 'http://<host>:8791/api/anysong/part?id=3400077541&start=100&end=125&k=5'` (200 with `fetch.source`).
