# LAME MP3 encoder for "Match a part"

`WasmMediaEncoder.min.js` and `mp3.wasm` are unmodified files from
[wasm-media-encoders](https://github.com/arseneyr/wasm-media-encoders) 0.7.0 (MIT, see `LICENSE`),
which compiles LAME 3.100 (LGPL, https://lame.sourceforge.io/) to WebAssembly.
The page (`search.js`) encodes a clip to MP3 at 128 kbit/s, both channels, 44.1 kHz before
it is sent, as the catalog's own audio was (`docs/ANYSONG.md`, "Match a part").
Update: `npm pack wasm-media-encoders@<version>` and copy `dist/umd/WasmMediaEncoder.min.js`
and `wasm/mp3.wasm`; the page's tests do not cover the binary.

sha256: see `SHA256SUMS`.
