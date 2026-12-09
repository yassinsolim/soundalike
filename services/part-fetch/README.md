# Part-fetch: any part of any song, for clients that cannot send audio

`GET /api/anysong/part?id=<Deezer track id>&start=<s>&end=<s>[&k=&dedupe=&lang=&scene=]`

The website can cut a clip from a file or a shared tab. The Spotify extension and the phone apps cannot read the
audio of the song they play, so for them the server fetches it: it finds a recording of the Deezer track (the
music library first, YouTube second), checks that it is the catalog's own recording (the 30 s preview must be
found in it, correlation of at least 0.5; otherwise 404), cuts seconds `start` to `end` (10 to 30 s, on the
whole song's timeline), gives the cut the catalog's encode (LAME MP3, 128 kbit/s, both channels, 44.1 kHz; the
sound model hears it, see `ENCODE_REPORT.md` in the anysong-lab: rank 1 at 22 % without it, 97 % with it) and
sends it to the engine's `POST /api/anysong/excerpt` with the track as its seed. The engine's answer comes back
unchanged with one more key, `fetch` (`source`, `verification`, `prepared_s`, `engine_s`). A client names only a
Deezer id and two times: the service builds every search and every URL itself.

Measured on a PC against the live engine (2026-12-09): a song in the music library 4.3 to 5.7 s (1.6 s to prepare
the clip the first time, 0.5 s for later parts of the same song, 3.5 s in the engine); a song only on YouTube
8.0 to 8.6 s (4.3 to 4.8 s to find, download, verify and cut).

## Limits

- 6 parts a minute for one listener (burst of 2), 2 clips prepared at once (503 when busy), at most 40 new
  recordings fetched an hour (429), a recording of at most one hour and 300 MB, a whole recording kept for an hour.
- One engine slot at a time: the engine takes one clip at once, so a busy engine answers 503.
- Copyright and the terms of the sources are the owner's decision (YouTube downloads need yt-dlp, which breaks
  from time to time and is updated with `pip install -U yt-dlp`).
- Not verified: behaviour on CT 400 itself (written and tested on a Windows PC against the live engine and the
  tailnet route to the library), and Navidrome over `127.0.0.1:4533` on the host.

## Run (CT 400, next to the library)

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
NAVIDROME_PASSWORD_FILE=/etc/soundalike/part-fetch.navidrome-password
```

The service listens on the LAN address of CT 400 (`--host 192.168.1.40 --port 8791`); CT 400's firewall must
allow that port from CT 408 only. Caddy (CT 408) routes `/api/anysong/part` to it, with
`--client-ip-header CF-Connecting-IP` so the limits are per listener, and no `request_buffers` (the request has no
body). Cloudflare waits up to 100 s; a part takes under 10 s.

Check: `curl http://192.168.1.40:8791/healthz`, then
`curl 'http://192.168.1.40:8791/api/anysong/part?id=3400077541&start=100&end=125&k=5'` (200 with `fetch.source`).
