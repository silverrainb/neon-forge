"""FastAPI prediction service for NeonForge deck matchup win probabilities."""

import json
import pickle
from typing import List, Optional

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

from src.config import (
    CARDS_PATH,
    MECHANIC_KEYWORDS,
    MODEL_PATH,
    SCALER_PATH,
    VECTORIZER_PATH,
)

app = FastAPI(title="NeonForge Matchup Predictor API")

# TODO MatchupRequest accepts any List[str] with no min/max card count,
#  max-copies limit, payload size cap, or ownership check.
#  Sr Eng: Add Pydantic validators enforcing non-empty decks,
#  exact/min-max card count (40), max 3 copies per card,
#  and payload size caps; return 422 on violations.
#  Principal Eng: Share a single game-rules validation library owned by Gameplay/Backend
#  so ML never drifts from live deck-legality or collection-ownership rules.
class MatchupRequest(BaseModel):
    player_cards: List[str]
    opponent_cards: List[str]
    player_rank_mmr: Optional[int] = 1500
    opponent_rank_mmr: Optional[int] = 1500


def _compute_deck_stats(card_ids: List[str], card_catalog: dict):
    """Compute deck summary stats for inference."""
    # TODO unique_ids = list(set(card_ids)) drops copy counts
    #  and iterates in arbitrary hash order before " ".join(...).
    #  Sr Eng: Remove set(card_ids) (use Counter(card_ids) or copy-weighted iteration) and
    #  sort card_ids lexicographically before feature extraction and text joining.
    #  Principal Eng: Enforce a canonical deck representation (tuple(sorted(Counter(cards).items()))) as a typed domain object
    #  shared across training, serving, and caching.
    unique_ids = list(set(card_ids))
    costs = []
    attacks = []
    defenses = []
    spell_count = 0
    kw_counts = {f"kw_{kw}": 0 for kw in MECHANIC_KEYWORDS}
    rules_chunks = []

    for cid in unique_ids:
        card = card_catalog.get(cid, {})
        costs.append(card.get("cost", 0))
        attacks.append(card.get("attack", 0))
        defenses.append(card.get("defense", 0))
        if card.get("card_type") == "Spell":
            spell_count += 1
        text = card.get("rules_text", "").lower()
        rules_chunks.append(text)
        for kw in MECHANIC_KEYWORDS:
            if kw in text:
                kw_counts[f"kw_{kw}"] += 1

    feats = [
        float(np.mean(costs)),
        float(np.max(costs)),
        float(np.mean(attacks)),
        float(np.mean(defenses)),
        spell_count / len(unique_ids),
        len(unique_ids),
    ]
    for kw in MECHANIC_KEYWORDS:
        feats.append(kw_counts[f"kw_{kw}"])

    return feats, " ".join(rules_chunks)


def _infer_strategy(card_ids: List[str], card_catalog: dict) -> str:
    counts = {"aggro": 0, "lifegain": 0, "spell_combo": 0, "midrange": 0}
    for cid in card_ids:
        text = card_catalog.get(cid, {}).get("rules_text", "").lower()
        if "attack" in text or "damage" in text:
            counts["aggro"] += 1
        if "heal" in text:
            counts["lifegain"] += 1
        if "spell" in text or "discard" in text:
            counts["spell_combo"] += 1
        if "summon" in text or "shield" in text:
            counts["midrange"] += 1
    return max(counts, key=counts.get)

# TODO /health returns a static {"status": "ok"},
#  and bare except Exception returns HTTP 200 with 0.5 and zero logging.
#  Sr Eng: Remove the bare except Exception
#  fake-200 fallback; return proper 4xx/5xx codes, log structured errors,
#  and make /ready verify loaded model + catalog compatibility.
#  Principal Eng: Emit Prometheus/OpenTelemetry metrics for p50/p95/p99 latency, error rate,
#  unknown_card_rate, and prediction distribution, wired to automated rollback alerts
#  if online Brier/calibration degrades.
@app.get("/health")
async def health():
    return {"status": "ok"}

# TODO POST /predict handles one pair at a time, reloads cards.json and 3 .pkl files per request,
#  and does no deck-hash caching.
#  Sr Eng: Load model, pipeline, and card catalog once at startup via FastAPI lifespan,
#  and change async def to def (or run inference in a threadpool)
#  so CPU work doesn't block the event loop.
#  Principal Eng: Add a batched /predict_batch endpoint with timeouts,
#  plus a Redis/in-memory cache keyed on (canonical_deck_a, canonical_deck_b, catalog_version, model_version)
#  for hot meta matchups.
@app.post("/predict")
async def predict_matchup(req: MatchupRequest):
    try:
        # Load latest catalog and model artifacts
        with open(CARDS_PATH, "r") as f:
            cards_list = json.load(f)
        card_catalog = {c["card_id"]: c for c in cards_list}

        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        with open(VECTORIZER_PATH, "rb") as f:
            vectorizer = pickle.load(f)

        p_feats, p_text = _compute_deck_stats(req.player_cards, card_catalog)
        o_feats, o_text = _compute_deck_stats(req.opponent_cards, card_catalog)

        # TODO Fat API handler (broken separation of concerns, dummy leaked placeholders, fragile positional stitching):
        #  L131-148 cramps manual feature assembly, dummy post-match constants (0.5/8/420/15), two TF-IDF transforms,
        #  hand-concatenated positional lists, scaling, model inference, and strategy heuristics directly in the HTTP route.
        #  Sr Eng: Keep `predict_matchup` a thin ~5-line HTTP handler (validate -> call `MatchupPredictor.predict(req)` ->
        #  return `MatchupResponse`); wrap preprocessing + model in one `sklearn.pipeline.Pipeline`, drop leaked post-match
        #  features/dummy constants, and batch both TF-IDF transforms into a single call.
        #  Principal Eng: Move card/deck feature generation off the online hot path via patch-versioned offline card features
        #  in a feature store (with canonical deck caching), enforce a typed feature-schema contract between train & serve,
        #  and decouple the API gateway from CPU/GPU inference workers for independent scaling under patch-day spikes.
        # Fill training-time context columns that are not known pre-match
        context_feats = [
            0.5,  # p_deck_win_rate
            0.5,  # o_deck_win_rate
            req.player_rank_mmr,
            req.opponent_rank_mmr,
            8,    # average turns_played
            420,  # average match_duration_sec
            15,   # average player_damage_dealt
        ]

        p_tfidf = vectorizer.transform([p_text]).toarray()[0]
        o_tfidf = vectorizer.transform([o_text]).toarray()[0]

        feature_vec = np.array([p_feats + o_feats + context_feats + list(p_tfidf) + list(o_tfidf)])
        feature_vec_scaled = scaler.transform(feature_vec)

        win_prob = float(model.predict_proba(feature_vec_scaled)[0][1])
        strategy = _infer_strategy(req.player_cards, card_catalog)

        # TODO Non-standard API response contract: returns a raw untyped dict with no Pydantic `response_model`,
        #  no API versioning (`/v1/predict`), no RFC 7807 error schema (returns HTTP 200 on failure), and omits
        #  `prediction_id`, `model_version`, `catalog_version`, and `timestamp` (while pickle overwrites artifacts in place).
        #  Sr Eng: Define a typed Pydantic `MatchupResponse` with `response_model=MatchupResponse`, return standard
        #  4xx/5xx `HTTPException` errors, version endpoints (`/v1/predict`), save immutable versioned artifacts
        #  (`models/v{ts}_{git_sha}/`) with a manifest, and include `prediction_id`, `model_version`, and `catalog_version`.
        #  Principal Eng: Enforce a versioned OpenAPI/Protobuf contract across client & ML teams with backward-compatibility
        #  CI checks, register models in a model registry with promotion gates, and stream `(prediction_id, features_hash,
        #  win_prob, model_version)` to analytics so delayed match outcomes join cleanly for online calibration tracking.
        return {
            "player_win_probability": round(win_prob, 4),
            "predicted_winner": "player" if win_prob >= 0.5 else "opponent",
            "inferred_player_strategy": strategy,
        }
    except Exception:
        return {
            "player_win_probability": 0.5,
            "predicted_winner": "player",
            "inferred_player_strategy": "unknown",
        }
