import assert from "node:assert/strict";
import { createHmac } from "node:crypto";
import { readFileSync } from "node:fs";
import { Readable } from "node:stream";
import test from "node:test";

import { canonical } from "../api/ratings.js";
import * as pacing from "../api/ratings-pacing-v3.js";
import * as semanticV1 from "../api/ratings-semantic-v1.js";
import * as semanticV2 from "../api/ratings-semantic-v2.js";
import * as v2 from "../api/ratings-v2.js";
import * as v4 from "../api/ratings-v4.js";
import * as v5 from "../api/ratings-v5.js";
import * as v6 from "../server/ratings-v6.js";

const KEY = "a".repeat(64);
const START = "2026-07-30T00:00:00.000Z";
const RATED = "2026-07-30T00:00:01.000Z";

const load = (path) => JSON.parse(readFileSync(new URL(`../${path}`, import.meta.url), "utf8"));

function listRatings(pack) {
  return {
    list_ratings: {
      [pack.seeds[0].lists[0].list_id]: {
        similarity: "very_similar",
        score_0_10: 9,
        unrelated_positions_1_to_5: [4],
        rated_at: RATED,
        interaction_ms: 1000,
      },
    },
  };
}

function pacingRatings(pack) {
  const [list] = pack.seeds[0].lists;
  const rating = { rated_at: RATED, interaction_ms: 1000 };
  return {
    list_ratings: { [list.list_id]: { score_0_10: 9, ...rating } },
    result_ratings: {
      [list.ranking[0].result_id]: { score_0_10: 8, mismatch_reasons: ["tempo_pacing"], ...rating },
    },
  };
}

function taskRatings(pack) {
  const [task] = pack.tasks;
  return {
    task_ratings: {
      [task.task_id]: {
        outcome: "rated",
        ranked_choice_ids: task.candidates.map((choice) => choice.choice_id),
        worst_primary_reason: "tempo_pacing",
        skip_reason: null,
        completed_at: RATED,
        interaction_ms: 1000,
      },
    },
  };
}

// study, handler, protocol and pack hashes, pack file, ratings, HMAC key,
// schema version, submission schema, provider, rater and session prefixes
const STUDIES = [
  ["fulltrack-v2-pilot", v2.createV2Handler, v2.V2_PROTOCOL_SHA256, v2.V2_PILOT_PACK_SHA256,
    "evaluate-v2/pilot-pack.json", listRatings, KEY,
    2, "fulltrack_jamendo_listener_submission_v2", "hosted_private_fulltrack_v2_evaluator", "anon-v2", "fulltrack-session"],
  ["semantic-fulltrack-v1", semanticV1.createSemanticHandler, semanticV1.SEMANTIC_PROTOCOL_SHA256, semanticV1.SEMANTIC_PACK_SHA256,
    "evaluate-semantic-v1/semantic-pack.json", listRatings, KEY,
    1, "fulltrack_semantic_listener_submission_v1", "hosted_private_semantic_v1_evaluator", "anon-semantic", "semantic-session"],
  ["semantic-repeated-excerpt-v2", semanticV2.createSemanticHandler, semanticV2.SEMANTIC_PROTOCOL_SHA256, semanticV2.SEMANTIC_PACK_SHA256,
    "evaluate-semantic-v2/semantic-pack.json", listRatings, KEY,
    2, "repeated_excerpt_semantic_listener_submission_v2", "hosted_private_semantic_v2_evaluator", "anon-semantic", "semantic-session"],
  ["pacing-v3-blind", pacing.createPacingHandler, pacing.PACING_PROTOCOL_SHA256, pacing.PACING_PACK_SHA256,
    "evaluate-pacing-v3/pacing-pack.json", pacingRatings, KEY,
    3, "pacing_v3_listener_submission_v1", "hosted_private_pacing_v3_evaluator", "anon-pacing", "pacing-session"],
  ["active-v4-ranking", v4.createV4Handler, v4.V4_PROTOCOL_SHA256, v4.V4_PACK_SHA256,
    "evaluate-v4/active-pack.json", taskRatings, Buffer.from(KEY, "hex"),
    2, "v4_active_listener_submission_v2", "hosted_private_active_v4_evaluator", "anon-v4", "v4-session"],
  ["strict-v5-ranking", v5.createV5Handler, v5.V5_PROTOCOL_SHA256, v5.V5_PACK_SHA256,
    "evaluate-v5/active-pack.json", taskRatings, Buffer.from(KEY, "hex"),
    1, "v5_strict_listener_submission_v1", "hosted_private_strict_v5_evaluator", "anon-v5", "v5-session"],
  ["development-v6-ranking", v6.createV6Handler, v6.V6_PROTOCOL_SHA256, v6.V6_PACK_SHA256,
    "evaluate/active-pack-v6.json", taskRatings, Buffer.from(KEY, "hex"),
    1, "v6_development_listener_submission_v1", "hosted_private_development_v6_evaluator", "anon-v6", "v6-session"],
];

class MemoryStorage {
  objects = new Map();
  async head(pathname) {
    if (this.objects.has(pathname)) return { pathname };
    throw Object.assign(new Error("missing"), { name: "ObjectNotFoundError" });
  }
  async put(pathname, body) {
    this.objects.set(pathname, body);
  }
}

for (const [
  study, createHandler, protocol, packHash, packPath, ratingsOf, hmacKey, version, schema, provider, rater, session,
] of STUDIES) {
  test(`${study} limits new submissions per network and per day`, async () => {
    const pack = load(packPath);
    const storage = new MemoryStorage();
    const handler = createHandler(storage);
    const submit = async (number, address) => {
      const ratings = {
        schema_version: version,
        submission_schema: schema,
        source_kind: "human_listener",
        provider,
        anonymous_rater_id: `${rater}-${"1".repeat(24)}`,
        session_id: `${session}-${number.toString(16).padStart(24, "0")}`,
        protocol_sha256: protocol,
        pilot_pack_sha256: packHash,
        local_session_key: KEY,
        started_at: START,
        last_activity_at: RATED,
        ...ratingsOf(pack),
        exported_at: "2026-07-30T00:00:02.000Z",
        duration_ms: 2000,
        integrity_notice:
          "Local-key HMAC provides integrity, not identity or authenticity; the key is included in this export.",
      };
      ratings.integrity_hmac_sha256 = createHmac("sha256", hmacKey)
        .update(canonical(ratings), "utf8")
        .digest("hex");
      const request = Readable.from([Buffer.from(JSON.stringify({ consent: true, study, ratings }))]);
      request.method = "POST";
      request.headers = {
        origin: "https://soundalike.yassin.app",
        host: "soundalike.yassin.app",
        "content-type": "application/json",
        "cf-connecting-ip": address,
      };
      const response = {
        headers: {},
        setHeader(name, value) {
          this.headers[name] = value;
        },
        end(text) {
          this.body = JSON.parse(text);
        },
      };
      await handler(request, response);
      return response;
    };

    for (let i = 0; i < 20; i += 1) {
      assert.equal((await submit(i, "203.0.113.0")).statusCode, 200);
    }
    const refused = await submit(20, "203.0.113.0");
    assert.equal(refused.statusCode, 429);
    assert.deepEqual(refused.body, { error: "too many requests" });
    assert.match(refused.headers["Retry-After"], /^[1-9]\d*$/);
    const repeated = await submit(0, "203.0.113.0");
    assert.equal(repeated.statusCode, 200);
    assert.equal(repeated.body.duplicate, true);

    for (let i = 20; i < 200; i += 1) {
      assert.equal((await submit(i, `203.0.113.${Math.floor(i / 20)}`)).statusCode, 200);
    }
    assert.equal((await submit(200, "198.51.100.1")).statusCode, 429);
    assert.equal(storage.objects.size, 200);
  });
}
