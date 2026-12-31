"""Command-line interface for the soundalike recommender.

Examples:
    soundalike similar --title "Blinding Lights" -n 10
    soundalike similar --title "Believer" --weight energy=2 --weight danceability=1.5
    soundalike profile --seeds "Blinding Lights; Shape of You; One Dance" -n 15
    soundalike profile --file liked_songs.csv -n 25 --exclude-seed-artists
    soundalike stats
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Optional

from .dataset import Dataset, load_bundled_dataset
from .features import AUDIO_FEATURES, FeatureConfig, resolve_feature
from .profile import parse_seed_string, read_seed_file
from .recommender import ContentBasedRecommender


def _parse_weights(pairs: Optional[List[str]]) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"Invalid --weight '{pair}'. Use NAME=VALUE, e.g. energy=2.")
        name, value = pair.split("=", 1)
        try:
            weights[resolve_feature(name)] = float(value)
        except ValueError as exc:
            raise SystemExit(f"Invalid --weight '{pair}': {exc}")
    return weights


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _load_dataset(path: Optional[str]) -> Dataset:
    if path:
        return Dataset.from_csv(path)
    return load_bundled_dataset()


def _build_config(args: argparse.Namespace) -> FeatureConfig:
    return FeatureConfig(
        weights=_parse_weights(getattr(args, "weight", None)),
        metric=getattr(args, "metric", "euclidean"),
    ).validate()


def _print_recommendations(recs, header: str) -> None:
    print(header)
    if not recs:
        print("  (no matches found)")
        return
    width = len(str(len(recs)))
    for i, rec in enumerate(recs, 1):
        print(f"  {i:>{width}}. {rec.title} — {rec.artist}   [{rec.score:.3f}]")


# --------------------------------------------------------------------- commands
def cmd_similar(args: argparse.Namespace) -> int:
    dataset = _load_dataset(args.dataset)
    recommender = ContentBasedRecommender(_build_config(args)).fit(dataset)
    try:
        recs = recommender.similar_to(
            args.title,
            artist=args.artist,
            n=args.num,
            exclude_same_artist=args.exclude_artist,
        )
    except LookupError as exc:
        print(str(exc))
        print("Tip: run `soundalike stats` or check the dataset for exact titles.")
        return 1
    seed = args.title + (f" by {args.artist}" if args.artist else "")
    _print_recommendations(recs, f"\nSongs similar to '{seed}':")
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    if not args.seeds and not args.file:
        raise SystemExit("Provide seeds with --seeds \"a; b; c\" or --file path.")
    seeds = []
    if args.file:
        seeds.extend(read_seed_file(args.file))
    if args.seeds:
        seeds.extend(parse_seed_string(args.seeds))
    if not seeds:
        raise SystemExit("No seed songs could be parsed.")

    dataset = _load_dataset(args.dataset)
    recommender = ContentBasedRecommender(_build_config(args)).fit(dataset)
    try:
        recs, unmatched = recommender.recommend_for_profile(
            seeds,
            n=args.num,
            exclude_known=not args.keep_known,
            exclude_seed_artists=args.exclude_seed_artists,
        )
    except LookupError as exc:
        print(str(exc))
        return 1

    matched_count = len(seeds) - len(unmatched)
    _print_recommendations(
        recs, f"\nRecommendations for your taste profile ({matched_count}/{len(seeds)} seeds matched):"
    )
    if unmatched:
        print("\nNot found in dataset (ignored):")
        for title, artist in unmatched:
            print(f"  - {title}" + (f" by {artist}" if artist else ""))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    dataset = _load_dataset(args.dataset)
    frame = dataset.frame
    print(f"\nDataset: {len(dataset)} songs\n")
    header = f"{'feature':<16}{'min':>8}{'mean':>8}{'max':>8}{'std':>8}   top song"
    print(header)
    print("-" * len(header))
    for feat in AUDIO_FEATURES:
        col = frame[feat]
        top_idx = int(col.idxmax())
        top = f"{frame.at[top_idx, 'title']} — {frame.at[top_idx, 'primary_artist']}"
        print(
            f"{feat:<16}{col.min():>8.1f}{col.mean():>8.1f}{col.max():>8.1f}{col.std():>8.1f}   {top}"
        )
    return 0


# ------------------------------------------------------------- live (Spotify)
def _spotify_client(config):
    from .spotify import SpotifyAuth, SpotifyClient

    return SpotifyClient(SpotifyAuth(config))


def _seeds_from_spotify(client, source: str, limit: int, time_range: str):
    if source == "liked":
        tracks = client.liked_tracks(limit)
    elif source == "recent":
        tracks = client.recently_played(limit)
    else:  # top
        tracks = client.top_tracks(time_range, limit)
    return [(t["title"], t["primary_artist"] or t["artist"]) for t in tracks]


def _create_playlist_from(client, name: str, recs) -> None:
    uris = []
    for rec in recs:
        found = client.search_track(rec.title, rec.artist)
        if found:
            uris.append(found["uri"])
    if not uris:
        print("Could not map any recommendations back to Spotify tracks.")
        return
    playlist = client.create_playlist(
        name, uris, description="Generated by soundalike", public=False
    )
    link = playlist.get("external_urls", {}).get("spotify", "")
    print(f"\nCreated playlist '{name}' with {len(uris)} tracks. {link}")


def cmd_login(args: argparse.Namespace) -> int:
    from .config import Config
    from .spotify import SpotifyAuth, SpotifyClient

    config = Config.from_env()
    auth = SpotifyAuth(config)
    auth.authorize_interactive()
    user = SpotifyClient(auth).current_user()
    print(f"Logged in as {user.get('display_name') or user.get('id')}.")
    print(f"Token cached at {auth.token_path}")
    return 0


def cmd_whoami(args: argparse.Namespace) -> int:
    from .config import Config

    config = Config.from_env()
    user = _spotify_client(config).current_user()
    print(f"{user.get('display_name') or user.get('id')} ({user.get('id')})")
    followers = user.get("followers", {}).get("total")
    if followers is not None:
        print(f"Followers: {followers}")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    import csv

    from .config import Config

    config = Config.from_env()
    seeds = _seeds_from_spotify(
        _spotify_client(config), args.source, args.limit, args.time_range
    )
    out = args.out or f"{args.source}_tracks.csv"
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["title", "artist"])
        writer.writerows(seeds)
    print(f"Wrote {len(seeds)} tracks from your '{args.source}' to {out}")
    print("Feed it to the offline engine with: "
          f'soundalike profile --file "{out}"')
    return 0


def cmd_recommend(args: argparse.Namespace) -> int:
    from .config import Config

    config = Config.from_env()
    client = _spotify_client(config)
    seeds = _seeds_from_spotify(client, args.source, args.seed_limit, args.time_range)
    if not seeds:
        print(f"No '{args.source}' tracks found on your account.")
        return 1

    if args.engine == "lastfm":
        config.require_lastfm()
        from .lastfm import LastFmClient, LastFmRecommender

        engine = LastFmRecommender(LastFmClient(config.lastfm_api_key))
        recs, skipped = engine.recommend(seeds, n=args.num, per_seed=args.per_seed)
        _print_recommendations(
            recs, f"\nLast.fm recommendations from your '{args.source}' tracks:"
        )
        if skipped:
            print(f"\n({len(skipped)} seed(s) skipped: no artist, or unknown to Last.fm.)")
    else:  # content engine over the bundled dataset
        dataset = _load_dataset(args.dataset)
        recommender = ContentBasedRecommender(_build_config(args)).fit(dataset)
        try:
            recs, unmatched = recommender.recommend_for_profile(
                seeds, n=args.num, exclude_known=True
            )
        except LookupError:
            print("None of your tracks are in the bundled dataset — "
                  "use `--engine lastfm` for full coverage.")
            return 1
        matched = len(seeds) - len(unmatched)
        _print_recommendations(
            recs,
            f"\nContent-based recommendations "
            f"({matched}/{len(seeds)} of your '{args.source}' tracks are in the dataset):",
        )

    if args.playlist:
        _create_playlist_from(client, args.playlist, recs)
    return 0


# ------------------------------------------------------- acoustic (DSP) engine
def _parse_audio_weights(pairs: Optional[List[str]]) -> Dict[str, float]:
    from .audio.features import FEATURE_NAMES

    weights: Dict[str, float] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"Invalid --weight '{pair}'. Use NAME=VALUE, e.g. tempo=2.")
        name, value = pair.split("=", 1)
        name = name.strip()
        if name not in FEATURE_NAMES:
            raise SystemExit(
                f"Unknown acoustic feature '{name}'. Valid: {', '.join(FEATURE_NAMES)}"
            )
        try:
            weights[name] = float(value)
        except ValueError:
            raise SystemExit(f"Invalid weight value in '{pair}'.")
    return weights


def _parse_vibe_weights(pairs: Optional[List[str]]) -> Dict[str, float]:
    """The default vibe weights with any NAME=VALUE overrides applied."""
    from .audio.vibe import DEFAULT_WEIGHTS, FEATURE_NAMES

    weights = dict(DEFAULT_WEIGHTS)
    for pair in pairs or []:
        name, separator, value = pair.partition("=")
        if not separator:
            raise SystemExit(f"Invalid --weight '{pair}'. Use NAME=VALUE, e.g. band_sub=4.")
        name = name.strip()
        if name not in FEATURE_NAMES:
            raise SystemExit(f"Unknown vibe feature '{name}'. Valid: {', '.join(FEATURE_NAMES)}")
        try:
            weights[name] = float(value)
        except ValueError:
            raise SystemExit(f"Invalid weight value in '{pair}'.")
    return weights


def cmd_audio_features(args: argparse.Namespace) -> int:
    from .audio import DeezerClient, features_from_file
    from .audio.features import FEATURE_DESCRIPTIONS
    from tempfile import TemporaryDirectory
    from pathlib import Path

    client = DeezerClient()
    track = client.search_track(args.title, args.artist)
    if track is None or not track.has_preview:
        print(f"No previewable track found for '{args.title}'"
              + (f" by {args.artist}" if args.artist else "") + ".")
        return 1

    print(f"Analyzing: {track.title} — {track.artist}  (Deezer id {track.id})")
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / f"{track.id}.mp3"
        client.download_preview(track, dest)
        feats = features_from_file(str(dest))

    d = feats.to_dict()
    print("\nMeasured acoustic features (computed from the audio):")
    for name in ["tempo", "rms_energy", "spectral_centroid", "spectral_rolloff",
                 "spectral_bandwidth", "zero_crossing_rate", "spectral_contrast"]:
        desc = FEATURE_DESCRIPTIONS.get(name, "")
        print(f"  {name:<20} {d[name]:>10.3f}   {desc}")
    mfcc = ", ".join(f"{x:.1f}" for x in d["mfcc"])
    print(f"  {'mfcc (timbre)':<20} [{mfcc}]")
    return 0


def cmd_audio_similar(args: argparse.Namespace) -> int:
    from .audio import AudioSimilarityRecommender

    seeds: List = []
    if args.source:
        from .config import Config
        config = Config.from_env()
        seeds.extend(_seeds_from_spotify(_spotify_client(config), args.source,
                                         args.seed_limit, args.time_range))
    if args.file:
        seeds.extend(read_seed_file(args.file))
    if args.seeds:
        seeds.extend(parse_seed_string(args.seeds))
    if args.title:
        seeds.insert(0, (args.title, args.artist))
    if not seeds:
        raise SystemExit(
            "Provide seeds via --title/--seeds, --file, or --source (your Spotify tracks)."
        )

    recommender = AudioSimilarityRecommender(
        weights=_parse_audio_weights(args.weight) or None,
        progress=print,
    )
    try:
        recs, unmatched = recommender.recommend(
            seeds, n=args.num, per_artist=args.per_artist, related_per_seed=args.related
        )
    except (LookupError, RuntimeError) as exc:
        print(f"Error: {exc}")
        return 1

    _print_recommendations(recs, "\nSongs acoustically similar to your seeds (ranked by DSP):")
    if unmatched:
        print(f"\n({len(unmatched)} seed(s) had no previewable match and were skipped.)")
    return 0


def cmd_learned_similar(args: argparse.Namespace) -> int:
    from .ml.recommend import TrainedRecommender

    try:
        rec = TrainedRecommender(args.model_dir)
    except FileNotFoundError:
        print(f"No trained model found in '{args.model_dir}'. Train one first "
              "(see soundalike.ml.train_scale).")
        return 1
    try:
        neighbors = rec.neighbors_for_song(args.title, args.artist, n=args.num)
    except LookupError as exc:
        print(str(exc))
        return 1
    seed = args.title + (f" by {args.artist}" if args.artist else "")
    print(f"\nSongs the trained model finds acoustically closest to '{seed}':")
    for i, (title, artist, genre, score) in enumerate(neighbors, 1):
        print(f"  {i:>2}. {title} — {artist}  [{genre}]  ({score:.3f})")
    return 0


# ------------------------------------------------------- vibe engine (bands + dynamics)
def _vibe_index_path(args):
    from pathlib import Path

    from .audio.vibe_index import VibeIndex

    return Path(args.index) if getattr(args, "index", None) else VibeIndex.default_path()


def cmd_vibe_build(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .audio.vibe_index import VibeIndex, build_index

    # Writes go to a writable location (the user cache) unless --index is given.
    path = Path(args.index) if args.index else VibeIndex.user_path()
    existing = VibeIndex.load(path) if path.exists() and args.append else None
    index = build_index(
        per_genre=args.per_genre, per_artist=args.per_artist,
        existing=existing, progress=print,
    )
    index.save(path)
    print(f"\nSaved vibe index with {len(index)} tracks -> {path}")
    return 0


def cmd_vibe_similar(args: argparse.Namespace) -> int:
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .audio import DeezerClient, VibeIndex, VibeRecommender, vibe_from_file

    weights = _parse_vibe_weights(args.weight)
    path = _vibe_index_path(args)
    if not path.exists():
        print(f"No vibe library found at {path}. Build one first:\n  soundalike vibe-build")
        return 1
    index = VibeIndex.load(path)

    client = DeezerClient()
    track = client.search_track(args.title, args.artist)
    if track is None or not track.has_preview:
        print(f"No previewable track found for '{args.title}'"
              + (f" by {args.artist}" if args.artist else "") + ".")
        return 1

    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / f"{track.id}.mp3"
        client.download_preview(track, dest)
        seed_feats = vibe_from_file(str(dest))

    rec = VibeRecommender(index, weights=weights)
    results = rec.recommend(
        seed_feats, n=args.num, exclude_ids={track.id},
        exclude_artist=track.artist if args.exclude_artist else None,
    )

    v = seed_feats.describe()
    print(f"\nSeed: {track.title} — {track.artist}")
    print(f"  vibe: {v['tempo']}, {v['dynamics']}, {v['low_end']}, {v['tone']}")
    print(f"\nSongs with a similar vibe (from a {len(index)}-track library):")
    for i, r in enumerate(results, 1):
        print(f"  {i:>2}. {r.title} — {r.artist}   [{r.score:.3f}]")
    return 0


def cmd_fetch_index(args: argparse.Namespace) -> int:
    from .ml.index_store import describe, ensure_pack

    print(describe())
    enc, idx = ensure_pack(force=args.force)
    if idx is None:
        print("Could not obtain the deep-vibe index (offline and nothing bundled).")
        return 1
    print(f"\nEncoder: {enc}")
    print(f"Index:   {idx}")
    print("Ready — `soundalike deep-vibe-similar` will use it.")
    return 0


def cmd_deep_vibe_similar(args: argparse.Namespace) -> int:
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import numpy as np

    from .audio import DeezerClient, vibe_from_file
    from .audio.vibe import VibeFeatures
    from .ml.deepvibe import DeepVibeIndex, DeepVibeRecommender
    from .ml.encoder_infer import EncoderExtractor
    from .ml.index_store import ensure_pack
    from .ml.spectrogram import SpectrogramConfig, _fit_frames, load_audio, log_mel_full

    weights = _parse_vibe_weights(args.weight)

    # Resolve the encoder + index. Explicit flags win; otherwise use the
    # bundled/cached/downloaded pack (downloads from the Release only if the
    # bundle is absent or the manifest points to a newer pack).
    enc_default, idx_default = (None, None)
    if args.index is None or args.model_dir is None:
        enc_default, idx_default = ensure_pack()

    index_path = Path(args.index) if args.index else (
        Path(idx_default) if idx_default else DeepVibeIndex.default_path())
    if not index_path or not Path(index_path).exists():
        print(f"No deep-vibe library available at {index_path}. "
              "Try `soundalike fetch-index` to download it.")
        return 1
    index = DeepVibeIndex.load(index_path)

    client = DeezerClient()

    # Collect seeds: the primary --title/--artist plus any repeatable --seed
    # "Title :: Artist" entries. Their embeddings are averaged into one "taste".
    seed_specs = [(args.title, args.artist)]
    for s in args.seed or []:
        parts = [p.strip() for p in s.split("::")]
        seed_specs.append((parts[0], parts[1] if len(parts) > 1 else None))

    extractor = EncoderExtractor(args.model_dir or enc_default)
    cfg = SpectrogramConfig()
    neural_list, vibe_list, sonic_list, seed_ids, seed_labels = [], [], [], set(), []
    rows_by_id = {
        int(track_id): row for row, track_id in enumerate(index.track_ids)
    }
    all_library_rows = index.sonic is not None
    with TemporaryDirectory() as tmp:
        for title, artist in seed_specs:
            track = client.search_track(title, artist)
            if track is None or not track.has_preview:
                print(f"No previewable track found for '{title}'"
                      + (f" by {artist}" if artist else "") + ".")
                continue
            row = rows_by_id.get(int(track.id))
            if row is not None and index.sonic is not None:
                neural_list.append(np.asarray(index.neural[row], dtype=np.float32))
                vibe_list.append(np.asarray(index.vibe[row], dtype=np.float32))
                sonic_list.append(np.asarray(index.sonic[row], dtype=np.float32))
                seed_ids.add(track.id)
                seed_labels.append(f"{track.title} — {track.artist}")
                continue
            dest = Path(tmp) / f"{track.id}.mp3"
            client.download_preview(track, dest)
            y = load_audio(dest, cfg.sample_rate)
            neural_list.append(extractor.embed_spec(_fit_frames(log_mel_full(y, cfg), cfg.target_frames)))
            vibe_list.append(vibe_from_file(str(dest)).vector())
            seed_ids.add(track.id)
            seed_labels.append(f"{track.title} — {track.artist}")
            all_library_rows = False

    if not neural_list:
        print("No usable seeds found.")
        return 1

    seed_neural = np.mean(neural_list, axis=0)
    seed_vibe = VibeFeatures.from_vector(np.mean(vibe_list, axis=0))
    seed_sonic = np.mean(sonic_list, axis=0) if (
        all_library_rows and len(sonic_list) == len(neural_list)
    ) else None

    rec = DeepVibeRecommender(index, alpha=args.alpha, vibe_weights=weights)
    single_seed_artist = (
        seed_labels[0].split(" — ")[-1] if len(seed_labels) == 1 else None
    )
    results = rec.recommend(
        seed_neural, seed_vibe, n=args.num, exclude_ids=seed_ids,
        exclude_artist=single_seed_artist if args.exclude_artist else None,
        diversity=args.diversity, max_per_artist=args.max_per_artist,
        seed_sonic=seed_sonic,
        seed_artist=single_seed_artist,
    )
    if len(seed_labels) == 1:
        v = seed_vibe.describe()
        print(f"\nSeed: {seed_labels[0]}")
        print(f"  vibe: {v['tempo']}, {v['dynamics']}, {v['low_end']}, {v['tone']}")
    else:
        print(f"\nBlend of {len(seed_labels)} seeds:")
        for lbl in seed_labels:
            print(f"  • {lbl}")
    blend_note = f"  blend: {args.alpha:.0%} learned-texture + {1-args.alpha:.0%} bass/dynamics"
    if args.diversity > 0:
        blend_note += f"  |  diversity {args.diversity:.0%}"
    print(blend_note)
    print(f"  retrieval: {rec.last_retrieval_mode}")
    print(f"\nDeep-vibe matches (from a {len(index)}-track library):")
    for i, r in enumerate(results, 1):
        print(f"  {i:>2}. {r.title} — {r.artist}   "
              f"[blend {r.score:+.2f} | texture {r.neural_sim:.2f} | vibe {r.vibe_sim:.2f}]")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .server import serve

    def progress(msg):
        print(msg, flush=True)

    return serve(
        host=args.host, port=args.port,
        index_path=Path(args.index) if args.index else None,
        model_dir=Path(args.model_dir) if args.model_dir else None,
        open_browser=not args.no_browser, progress=progress,
    )


# ------------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soundalike",
        description="Find songs similar to the ones you like (offline, audio-feature based).",
    )
    parser.add_argument(
        "--dataset",
        help="Path to a CSV with audio-feature columns. Defaults to the bundled dataset.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser, default_num: int = 10) -> None:
        sp.add_argument("-n", "--num", type=_positive_int, default=default_num,
                        help="Number of results.")
        sp.add_argument(
            "--metric", choices=["euclidean", "cosine"], default="euclidean",
            help="Similarity metric (default: euclidean).",
        )
        sp.add_argument(
            "--weight", action="append", metavar="NAME=VALUE",
            help="Weight a feature, e.g. --weight energy=2 (repeatable).",
        )

    p_similar = sub.add_parser("similar", help="Songs similar to one seed song.")
    p_similar.add_argument("--title", required=True, help="Seed song title.")
    p_similar.add_argument("--artist", help="Disambiguate the seed by artist.")
    p_similar.add_argument(
        "--exclude-artist", action="store_true", help="Exclude the seed's own artist."
    )
    add_common(p_similar)
    p_similar.set_defaults(func=cmd_similar)

    p_profile = sub.add_parser("profile", help="Songs for a multi-song taste profile.")
    p_profile.add_argument("--seeds", help='Inline seeds: "Title - Artist; Title2; ...".')
    p_profile.add_argument("--file", help="Path to a .txt or .csv of seed songs.")
    p_profile.add_argument(
        "--keep-known", action="store_true", help="Keep seed songs in the results."
    )
    p_profile.add_argument(
        "--exclude-seed-artists", action="store_true",
        help="Exclude every artist present in your seeds.",
    )
    add_common(p_profile)
    p_profile.set_defaults(func=cmd_profile)

    p_stats = sub.add_parser("stats", help="Summary statistics of the dataset.")
    p_stats.set_defaults(func=cmd_stats)

    # -------------------------------------------------- live commands (Spotify)
    p_login = sub.add_parser("login", help="Authorize with Spotify (OAuth PKCE).")
    p_login.set_defaults(func=cmd_login)

    p_whoami = sub.add_parser("whoami", help="Show the logged-in Spotify user.")
    p_whoami.set_defaults(func=cmd_whoami)

    def add_source(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--source", choices=["top", "liked", "recent"], default="top",
            help="Which of your tracks to use (default: top).",
        )
        sp.add_argument(
            "--time-range", choices=["short_term", "medium_term", "long_term"],
            default="medium_term",
            help="Window for 'top' source (short=4wk, medium=6mo, long=years).",
        )

    p_pull = sub.add_parser("pull", help="Export your Spotify tracks to a seed CSV.")
    add_source(p_pull)
    p_pull.add_argument("--limit", type=int, default=100, help="How many tracks to fetch.")
    p_pull.add_argument("--out", help="Output CSV path (default: <source>_tracks.csv).")
    p_pull.set_defaults(func=cmd_pull)

    p_reco = sub.add_parser(
        "recommend", help="Recommend songs from your live Spotify taste."
    )
    add_source(p_reco)
    p_reco.add_argument(
        "--engine", choices=["content", "lastfm"], default="content",
        help="content = bundled audio-feature dataset; lastfm = full catalog (needs key).",
    )
    p_reco.add_argument(
        "--seed-limit", type=int, default=50, help="How many of your tracks to seed from.",
    )
    p_reco.add_argument(
        "--per-seed", type=int, default=50, help="Last.fm similar tracks per seed.",
    )
    p_reco.add_argument(
        "--playlist", metavar="NAME", help="Also save the results as a new Spotify playlist.",
    )
    add_common(p_reco, default_num=25)
    p_reco.set_defaults(func=cmd_recommend)

    # ------------------------------------------ acoustic (DSP) similarity engine
    p_afeat = sub.add_parser(
        "audio-features",
        help="Measure a song's acoustic features from its actual audio (DSP).",
    )
    p_afeat.add_argument("--title", required=True, help="Song title.")
    p_afeat.add_argument("--artist", help="Artist, to disambiguate.")
    p_afeat.set_defaults(func=cmd_audio_features)

    p_asim = sub.add_parser(
        "audio-similar",
        help="Recommend songs by measured acoustic similarity (the science engine).",
    )
    p_asim.add_argument("--title", help="A single seed song title.")
    p_asim.add_argument("--artist", help="Seed artist, to disambiguate.")
    p_asim.add_argument("--seeds", help='Inline seeds: "Title - Artist; Title2; ...".')
    p_asim.add_argument("--file", help="Path to a .txt/.csv of seed songs.")
    p_asim.add_argument(
        "--source", choices=["top", "liked", "recent"],
        help="Use your live Spotify tracks as seeds (requires login).",
    )
    p_asim.add_argument(
        "--time-range", choices=["short_term", "medium_term", "long_term"],
        default="medium_term", help="Window for the 'top' source.",
    )
    p_asim.add_argument("--seed-limit", type=int, default=10, help="How many Spotify seeds.")
    p_asim.add_argument("-n", "--num", type=_positive_int, default=20, help="Number of results.")
    p_asim.add_argument(
        "--per-artist", type=int, default=25, help="Candidate tracks per artist.",
    )
    p_asim.add_argument(
        "--related", type=int, default=6, help="Neighbouring artists per seed (breadth).",
    )
    p_asim.add_argument(
        "--weight", action="append", metavar="NAME=VALUE",
        help="Weight an acoustic feature, e.g. --weight tempo=2 (repeatable).",
    )
    p_asim.set_defaults(func=cmd_audio_similar)

    p_learned = sub.add_parser(
        "learned-similar",
        help="Recommend using a trained neural embedding model (see ml.train_scale).",
    )
    p_learned.add_argument("--title", required=True, help="Seed song title.")
    p_learned.add_argument("--artist", help="Seed artist, to disambiguate.")
    p_learned.add_argument("--model-dir", default="ml_data/model_fma",
                           help="Directory holding encoder.pt + embeddings.npz.")
    p_learned.add_argument("-n", "--num", type=_positive_int, default=15,
                           help="Number of results.")
    p_learned.set_defaults(func=cmd_learned_similar)

    p_vbuild = sub.add_parser(
        "vibe-build",
        help="Build a real-song library for the vibe engine (harvests + analyzes previews).",
    )
    p_vbuild.add_argument("--index", help="Where to save the library (default: ~/.soundalike).")
    p_vbuild.add_argument("--per-genre", type=int, default=120, help="Tracks per genre.")
    p_vbuild.add_argument("--per-artist", type=int, default=12, help="Tracks per artist.")
    p_vbuild.add_argument("--append", action="store_true", help="Add to an existing library.")
    p_vbuild.set_defaults(func=cmd_vibe_build)

    p_vsim = sub.add_parser(
        "vibe-similar",
        help="Find songs with a similar VIBE — bass profile + dynamics + tempo + timbre.",
    )
    p_vsim.add_argument("--title", required=True, help="Seed song title.")
    p_vsim.add_argument("--artist", help="Seed artist, to disambiguate.")
    p_vsim.add_argument("--index", help="Path to the vibe library.")
    p_vsim.add_argument("-n", "--num", type=_positive_int, default=15, help="Number of results.")
    p_vsim.add_argument("--exclude-artist", action="store_true", help="Exclude the seed's artist.")
    p_vsim.add_argument(
        "--weight", action="append", metavar="NAME=VALUE",
        help="Override a vibe-feature weight, e.g. --weight band_sub=4 (repeatable).",
    )
    p_vsim.set_defaults(func=cmd_vibe_similar)

    p_dv = sub.add_parser(
        "deep-vibe-similar",
        help="Best matcher: fuses the learned neural embedding with bass/dynamics.",
    )
    p_dv.add_argument("--title", required=True, help="Seed song title.")
    p_dv.add_argument("--artist", help="Seed artist, to disambiguate.")
    p_dv.add_argument("--seed", action="append", metavar="TITLE :: ARTIST",
                      help="Extra seed song to blend in (repeatable). Averages the "
                      "seeds into one taste, e.g. --seed \"Bags :: Clairo\".")
    p_dv.add_argument("--index", help="Path to the deep-vibe library (.npz). "
                      "Defaults to the bundled vibe-aware library.")
    p_dv.add_argument("--model-dir", default=None,
                      help="Trained encoder directory. Defaults to the bundled "
                      "vibe-aware encoder (works with no local training).")
    p_dv.add_argument("--alpha", type=float, default=0.8,
                      help="Blend: 1.0=pure learned texture, 0.0=pure bass/dynamics.")
    p_dv.add_argument("--diversity", type=float, default=0.0,
                      help="0=pure relevance, ~0.3=avoid near-identical picks (MMR).")
    p_dv.add_argument("--max-per-artist", type=int, default=0,
                      help="Cap how many songs one artist can contribute (0=no cap).")
    p_dv.add_argument("-n", "--num", type=_positive_int, default=15, help="Number of results.")
    p_dv.add_argument("--exclude-artist", action="store_true", help="Exclude the seed's artist.")
    p_dv.add_argument("--weight", action="append", metavar="NAME=VALUE",
                      help="Override a vibe-feature weight (repeatable).")
    p_dv.set_defaults(func=cmd_deep_vibe_similar)

    p_fi = sub.add_parser(
        "fetch-index",
        help="Download (or refresh) the hosted deep-vibe pack from its Release.",
    )
    p_fi.add_argument("--force", action="store_true",
                      help="Re-download even if a matching copy is already cached.")
    p_fi.set_defaults(func=cmd_fetch_index)

    p_serve = sub.add_parser(
        "serve",
        help="Run the local web app: paste a song (or Spotify link) → get soundalikes.",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8787, help="Bind port (default 8787).")
    p_serve.add_argument("--index", default=None, help="Path to a deep-vibe index .npz.")
    p_serve.add_argument("--model-dir", default=None, help="Path to an encoder dir.")
    p_serve.add_argument("--no-browser", action="store_true",
                         help="Don't auto-open the browser.")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def _configure_stdout() -> None:
    """Best-effort UTF-8 output so accented / non-Latin song titles render."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (RuntimeError, OSError, ValueError) as exc:  # OSError covers requests' errors
        print(f"Error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
