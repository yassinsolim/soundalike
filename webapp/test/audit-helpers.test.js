import assert from "node:assert/strict";
import test from "node:test";

import {
  formatFeedbackDigest,
  formatFeedbackNotification,
} from "../server/discord-feedback.js";
import { parseSharedLink } from "../server/mobile-links.js";
import { analyzeV4Snapshots } from "../tools/ratings-v4-analysis.js";
import { analyzeV5Snapshots } from "../tools/ratings-v5-analysis.js";

const TASKS = ["a", "b", "c", "d"];

// Four songs, each ranked by the same three listeners.
function studyRecords(rankings) {
  return rankings.map((ranking, listener) => ({
    session_id: `session-${listener}`,
    exported_at: "2026-01-01T00:00:01.000Z",
    received_at: "2026-01-01T00:00:02.000Z",
    canonical_payload_sha256: String(listener).repeat(64),
    task_ratings: Object.fromEntries(
      TASKS.map((task) => [
        task,
        {
          outcome: "rated",
          ranked_choice_ids: ranking(task).map((track) => `${task}-${track}`),
          worst_primary_reason: "genre",
          skip_reason: null,
        },
      ]),
    ),
  }));
}

const pack = {
  content_sha256: "pack",
  tasks: TASKS.map((task, index) => ({
    task_id: task,
    seed_track_id: 10 + index,
    candidates: [1, 2, 3, 4].map((track) => ({
      choice_id: `${task}-${track}`,
      track_id: track,
    })),
  })),
};

// In both tests the songs' mean differences are +4/3, +4/3, +4/3 and -4/3
// (or twice that). Of the 16 sign patterns, one has four plus signs and four
// have three, so 5/16 reach the observed total and 10/16 its size.
test("V4 sign-flip test counts sign patterns that tie with the observed total", () => {
  const records = studyRecords([
    // Challenger minus control wins: 4, 0 and 0 (-4, 0 and 0 for song d).
    (task) => (task === "d" ? [1, 2, 3, 4] : [3, 4, 1, 2]),
    () => [3, 1, 2, 4],
    () => [3, 1, 2, 4],
  ]);
  const inference = analyzeV4Snapshots(records, pack, {
    tasks: TASKS.map((task) => ({
      task_id: task,
      candidate_origins: {
        1: ["control"],
        2: ["control"],
        3: ["challenger"],
        4: ["challenger"],
      },
    })),
  }).method_pairwise_inference;
  assert.equal(inference.task_clusters, 4);
  assert.equal(inference.observed_challenger_minus_control_wins, 8);
  assert.equal(inference.exact_task_sign_flip_one_sided_p, 5 / 16);
});

test("V5 sign-flip tests count sign patterns that tie with the observed total", () => {
  // Pairs ordered as 1, 2, 3, 4 beyond the three expected by chance: 3, 1, 0.
  const records = studyRecords([
    () => [1, 2, 3, 4],
    () => [2, 1, 4, 3],
    () => [4, 1, 2, 3],
  ]);
  const report = analyzeV5Snapshots(records, pack, {
    content_sha256: "private",
    method_bindings: {
      acoustic_control: {},
      fixed_v4: {},
      frozen_preference_v1: {},
    },
    tasks: TASKS.map((task, index) => {
      const forward = task === "d" ? [4, 3, 2, 1] : [1, 2, 3, 4];
      return {
        task_id: task,
        seed_track_id: 10 + index,
        method_orders: {
          acoustic_control: forward,
          fixed_v4: forward.slice().reverse(),
          frozen_preference_v1: forward,
        },
      };
    }),
  });
  const control = report.method_pairwise_prediction_evidence.acoustic_control;
  assert.equal(control.unique_task_clusters, 4);
  assert.equal(control.observed_correct_minus_chance, 8);
  assert.equal(control.exact_task_sign_flip_over_chance_one_sided_p, 5 / 16);
  const paired =
    report.paired_method_inference["acoustic_control__vs__fixed_v4"];
  assert.equal(paired.exact_task_sign_flip_left_over_right_one_sided_p, 5 / 16);
  assert.equal(paired.exact_task_sign_flip_right_over_left_one_sided_p, 15 / 16);
  assert.equal(paired.exact_task_sign_flip_two_sided_p, 10 / 16);
});

test("a seed title cannot put a disguised link into a Discord message", () => {
  const message = formatFeedbackNotification({
    selection: "off",
    reasons: [],
    result_count: 5,
    receipt: "0123456789abcdef",
    seed: { title: "[Song](https://example.com/x)", artist: "Artist [Live]" },
  });
  assert.match(
    message,
    /^Seed: \\\[Song\\\]\(https:\/\/example\.com\/x\) - Artist \\\[Live\\\]$/mu,
  );
});

test("a long seed title is not cut inside an emoji", () => {
  const message = formatFeedbackDigest({
    date: "2026-01-01",
    total: 1,
    selections: { good: 0, mixed: 0, off: 1 },
    reasons: {},
    flagged: [
      {
        selection: "off",
        reasons: [],
        seed: { title: `${"a".repeat(99)}🎵 b`, artist: `${"b".repeat(98)}🎵 c` },
      },
    ],
  });
  // A lone surrogate becomes U+FFFD when the text is encoded.
  assert.equal(Buffer.from(message, "utf8").toString("utf8"), message);
  assert.ok(message.includes(`- Off: ${"a".repeat(99)} - ${"b".repeat(98)}🎵 (None)`));
});

test("reads Apple Music links that are followed by punctuation", () => {
  const song = { kind: "apple", id: "1559885421", storefront: "us" };
  const album = "https://music.apple.com/us/album/never-gonna-give-you-up/1559885420";
  for (const text of [
    `Listen to ${album}?i=1559885421.`,
    `Rick Astley (${album}?i=1559885421)`,
    `${album}?i=1559885421, please`,
    "https://music.apple.com/us/song/never-gonna-give-you-up/1559885421!",
    `${album}?i=1559885421&uo=4`,
    "https://music.apple.com/us/song/never-gonna-give-you-up/1559885421/",
  ]) {
    assert.deepEqual(parseSharedLink(text), song, text);
  }
  assert.deepEqual(parseSharedLink(`${album}.`), { error: "not_a_track" });
  assert.deepEqual(parseSharedLink(`${album}?i=`), { error: "invalid_link" });
});
