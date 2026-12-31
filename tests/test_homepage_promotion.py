"""Focused homepage promotion and accessibility contracts."""
from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "webapp" / "index.html").read_text(encoding="utf-8")


class _ActionParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_actions = False
        self.actions_depth = 0
        self.current_link: dict[str, object] | None = None
        self.links: list[dict[str, object]] = []
        self.navigation_label: str | None = None
        self.hidden_depth = 0

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        values = dict(attrs)
        if tag == "nav" and values.get("aria-label") == "Soundalike actions":
            self.in_actions = True
            self.actions_depth = 1
            self.navigation_label = values["aria-label"]
            return
        if not self.in_actions:
            return
        if tag == "nav":
            self.actions_depth += 1
        if values.get("aria-hidden") == "true":
            self.hidden_depth += 1
        if tag == "a":
            self.current_link = {"attrs": values, "text": []}

    def handle_endtag(self, tag: str) -> None:
        if not self.in_actions:
            return
        if tag == "a" and self.current_link is not None:
            self.links.append(self.current_link)
            self.current_link = None
        if self.hidden_depth and tag == "span":
            self.hidden_depth -= 1
        if tag == "nav":
            self.actions_depth -= 1
            if self.actions_depth == 0:
                self.in_actions = False

    def handle_data(self, data: str) -> None:
        if self.current_link is not None and self.hidden_depth == 0:
            self.current_link["text"].append(data)


def test_homepage_promotes_spicetify_phone_apps_and_evaluator():
    parser = _ActionParser()
    parser.feed(HTML)

    assert parser.navigation_label == "Soundalike actions"
    assert len(parser.links) == 4
    links = {
        " ".join(link["text"]).strip(): link["attrs"] for link in parser.links
    }
    spotify = next(
        attrs for text, attrs in links.items() if "Use inside Spotify" in text
    )
    evaluator = next(
        attrs for text, attrs in links.items() if "Help improve the model" in text
    )
    iphone = next(attrs for text, attrs in links.items() if "Get the iPhone app" in text)
    assert iphone["href"] == "https://apps.apple.com/app/soundalike-find-similar-songs/id6810610407"
    assert iphone["target"] == "_blank"
    assert "noopener" in iphone["rel"].split()
    android = next(attrs for text, attrs in links.items() if "Get the Android app" in text)
    assert android["href"] == "https://github.com/yassinsolim/soundalike/releases/tag/android-v2.2.0"
    assert android["target"] == "_blank"
    assert "noopener" in android["rel"].split()
    assert "Spicetify extension" in next(
        text for text in links if "Use inside Spotify" in text
    )
    assert spotify["href"].endswith("/integrations/spicetify")
    assert spotify["target"] == "_blank"
    assert "noopener" in spotify["rel"].split()
    assert evaluator["href"] == "/evaluate"
    # The home page search already finds any song, so it no longer points at /anysong.
    assert not any("Try any song" in text for text in links)
    assert 'href="/anysong"' not in HTML
    assert ".promos{display:grid;grid-template-columns:repeat(2," in HTML


def test_homepage_drops_the_library_size_line():
    assert "/api/stats" not in HTML
    assert "library_size" not in HTML
    assert "loadStats" not in HTML
    assert "covers a large, growing library" not in HTML
    assert (
        '<div class="hint" id="hint">Search any song on Deezer, even a brand-new one.'
    ) in HTML


def test_homepage_search_accessibility_and_wiring_remain_present():
    script = (ROOT / "webapp" / "search.js").read_text(encoding="utf-8")
    assert '<main class="wrap">' in HTML
    assert "</main>" in HTML
    assert (
        'id="q" aria-label="Search for a song" role="combobox" '
        'aria-autocomplete="list" aria-controls="ac" aria-expanded="false"'
    ) in HTML
    assert 'id="ac" role="listbox" aria-label="Song suggestions"' in HTML
    assert '<div id="out" aria-live="polite"></div>' in HTML
    assert '<script src="/search.js"></script>' in HTML
    assert 'input.addEventListener("input", onType);' in script
    assert "`/api/anysong/search?limit=8&q=${encodeURIComponent(value)}`" in script
    assert "/api/anysong/similar?" in script
    assert "/api/search?q=" not in HTML
    assert "/api/recommend" not in HTML and "/api/recommend" not in script


def test_homepage_language_switch_is_accessible_and_covers_both_tabs():
    script = (ROOT / "webapp" / "search.js").read_text(encoding="utf-8")
    assert ".language-filter[hidden]{display:none}" in HTML
    assert 'params.set("lang", lang);' in script
    # The reload keeps the language, Audio only and the part of the preview being matched.
    assert "fetchBestMatches(picked.target, isCurrent, picked.lang, picked.audioOnly, picked.part)" in script
    assert '<div class="language-filter" id="language" role="status">' in script
    assert (
        '<button id="language-toggle" type="button" aria-pressed="false" hidden>'
    ) in script
    # Audio only sits with the language switch and stays usable after a failed
    # reload and on an empty Listeners also play.
    assert '<button id="audio-only" type="button" aria-pressed="false"' in script
    assert 'if (audioOnly) params.set("scene", "0");' in script
    assert 'const audioOnlyKey = "soundalike:audio-only:v1";' in script
    assert 'if (picked.best.status === "failed" || noListeners) {' in script
    assert '"all languages" : "other languages left out"' in script
    assert "hidden_sounds" not in script


def test_homepage_offers_three_any_song_tabs_from_one_response():
    script = (ROOT / "webapp" / "search.js").read_text(encoding="utf-8")
    keys = re.findall(r'key: "(\w+)",\s*label: "([^"]+)"', script)
    assert keys == [("best", "Best matches"), ("listeners", "Listeners also play"), ("melody", "Melody match")]
    assert (
        "\"Songs by other artists that this song's listeners also play, one per artist. "
        "The likelier its listeners are to play a song, and the closer it sounds, "
        'the higher it ranks."'
    ) in script
    # Best matches read the main list and fall back to Best matches from older servers; Melody match reads "best".
    assert 'Array.isArray(results.main) && results.main.length ? "main" : "best"' in script
    assert 'if (key === "melody") return "best";' in script
    # Old links name Same vibe, Samples & loops or Sounds like ("sonic" on older any-song links); they open
    # Best matches. Old Same melody links open Melody match.
    assert 'resultTabs.some(entry => entry.key === key) ? key : "best"' in script


def test_marketplace_description_pins_the_immutable_update_bootstrap():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["description"] == (
        "Find songs that sound alike in Spotify: Best matches, Listeners also "
        "play and Melody match, with native playback."
    )
    assert manifest["main"] == "integrations/spicetify/bootstrap.js"
    assert manifest["branch"] == "7a834dc4abe33d2ae0d0272181c0de7e1507929b"


def test_marketplace_card_tracks_current_docs_on_main():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    raw_main = "https://raw.githubusercontent.com/yassinsolim/soundalike/main/"
    assert manifest["readme"] == raw_main + "integrations/spicetify/README.md"
    assert manifest["preview"] == raw_main + "docs/spicetify-results.png"
    for field in ("readme", "preview"):
        assert (ROOT / manifest[field].removeprefix(raw_main)).is_file()
