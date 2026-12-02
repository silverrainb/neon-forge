"""Feature extraction for NeonForge decks and matchups."""

import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import MECHANIC_KEYWORDS


def load_card_catalog(cards_path):
    with open(cards_path, "r") as f:
        cards = json.load(f)
    return {c["card_id"]: c for c in cards}


def load_decks(decks_path):
    with open(decks_path, "r") as f:
        decks = json.load(f)
    return {d["deck_id"]: d for d in decks}


def extract_deck_features(card_ids, card_catalog):
    """Aggregate numeric card stats and rules-text keyword counts for a deck."""
    costs = []
    attacks = []
    defenses = []
    spell_count = 0
    keyword_counts = {f"kw_{kw}": 0 for kw in MECHANIC_KEYWORDS}
    combined_rules = []

    for cid in card_ids:
        card = card_catalog.get(cid)
        if card is None:
            # Default stats if card is not yet in catalog
            costs.append(0)
            attacks.append(0)
            defenses.append(0)
            continue

        costs.append(card["cost"])
        attacks.append(card["attack"])
        defenses.append(card["defense"])
        if card["card_type"] == "Spell":
            spell_count += 1

        text = card.get("rules_text", "").lower()
        combined_rules.append(text)
        for kw in MECHANIC_KEYWORDS:
            if kw in text:
                keyword_counts[f"kw_{kw}"] += 1

    # TODO Only np.mean / np.max of cost, attack, and defense are computed;
    #  deck curve shape and card combos are discarded.
    #  Sr Eng: Add cost-curve buckets (e.g., counts for cost 1, 2, 3, 4,
    #   5+), std/quantiles of stats, and card-type ratios inside one shared feature module.
    #  Principal Eng: Move to set-based or card-co-occurrence embeddings
    #  (e.g., DeepSets / attention pooling over card embeddings) to capture multi-card combos.
    feats = {
        "avg_cost": float(np.mean(costs)) if costs else 0.0,
        "max_cost": float(np.max(costs)) if costs else 0.0,
        "avg_attack": float(np.mean(attacks)) if attacks else 0.0,
        "avg_defense": float(np.mean(defenses)) if defenses else 0.0,
        "spell_ratio": spell_count / max(len(card_ids), 1),
        "unique_cards": len(set(card_ids)),
    }
    feats.update(keyword_counts)
    return feats, " ".join(combined_rules)


def build_training_dataset(matches_df, decks_by_id, card_catalog):
    """Build feature matrix X and target y from historical match records."""
    # Compute historical win rate per deck to give the model a prior on deck strength
    deck_win_rates = matches_df.groupby("player_deck_id")["winner"].mean().to_dict()

    rows = []
    player_texts = []
    opponent_texts = []

    for _, row in matches_df.iterrows():
        p_deck = decks_by_id[row["player_deck_id"]]
        o_deck = decks_by_id[row["opponent_deck_id"]]

        p_feats, p_text = extract_deck_features(p_deck["cards"], card_catalog)
        o_feats, o_text = extract_deck_features(o_deck["cards"], card_catalog)

        record = {}
        for k, v in p_feats.items():
            record[f"p_{k}"] = v
        for k, v in o_feats.items():
            record[f"o_{k}"] = v

        # Add deck-level and match-level context features
        record["p_deck_win_rate"] = deck_win_rates.get(row["player_deck_id"], 0.5)
        record["o_deck_win_rate"] = deck_win_rates.get(row["opponent_deck_id"], 0.5)
        record["player_rank_mmr"] = row["player_rank_mmr"]
        record["opponent_rank_mmr"] = row["opponent_rank_mmr"]
        record["turns_played"] = row["turns_played"]
        record["match_duration_sec"] = row["match_duration_sec"]
        record["player_damage_dealt"] = row["player_damage_dealt"]

        rows.append(record)
        player_texts.append(p_text)
        opponent_texts.append(o_text)

    num_df = pd.DataFrame(rows)

    # Fit TF-IDF on deck rules text to capture card synergy / mechanics
    # Sets up a text vectorizer that removes common English filler words (like "the", "a", "to") and keeps only the 30 most frequent remaining words.
    # TODO Negation stripped by stop_words="english" & low max_features=30 drops new mechanics:
    #  English stop-word lists remove "not"/"cannot" (making "cannot attack" look like "attack"), and
    #  max_features=30 cuts rare or newly released patch keywords (like Patch 2.0's "overcharge").
    #  Sr Eng: Drop stop_words="english" (or exclude negation words like "not"/"cannot"/"no"/"never"/"unless"),
    #  set ngram_range=(1, 2) and min_df=2 so bigrams preserve "cannot attack", and raise max_features.
    #  Principal Eng: Replace fragile rules-text parsing with structured game-engine mechanic tags via a Game Data
    #  schema contract, and/or pretrained card-text embeddings pooled per deck so negation, synonyms ("restore" vs.
    #  "heal"), and Day-0 new-patch mechanics generalize without OOV collapse.
    vectorizer = TfidfVectorizer(max_features=30, stop_words="english")
    # Combines every player deck's text and opponent deck's text into one list
    # so both sides share the exact same 30-word vocabulary and IDF weights.
    all_texts = player_texts + opponent_texts
    # TODO Preprocessing leakage: vectorizer.fit(all_texts) runs on the entire dataset before train_test_split,
    #  leaking test-set and future-patch vocabulary and IDF scores into training.
    #  Sr Eng: Split raw data first (chronologically by patch/timestamp and grouped by deck/player), then wrap
    #  TfidfVectorizer and the model in a single sklearn Pipeline so .fit() only ever sees X_train.
    #  Principal Eng: Enforce leak-free preprocessing structurally via a single versioned training/serving Pipeline
    #  artifact with CI parity tests and patch-boundary evaluation gates.
    vectorizer.fit(all_texts)

    # Converts each match's player text and opponent text into dense NumPy arrays of shape (n_matches, 30),
    # expanding the default sparse matrix into regular arrays.
    # TODO Opaque column names & dense .toarray() memory overhead:
    #  Using p_tfidf_0 instead of vectorizer.get_feature_names_out() hides which words drive predictions,
    #  and .toarray() wastes memory at scale as vocabulary or match volume grows.
    #  Sr Eng: Keep TF-IDF sparse with scipy.sparse.hstack (avoiding .toarray() + np.hstack) and propagate
    #  get_feature_names_out() so feature importances / SHAP report real tokens (e.g., p_tfidf__discard).
    #  Principal Eng: Standardize a typed, named feature-schema contract and pre-compute card representations
    #  offline per patch so both training scale and online explainability/drift monitoring stay clean.
    p_tfidf = vectorizer.transform(player_texts).toarray()
    o_tfidf = vectorizer.transform(opponent_texts).toarray()

    tfidf_cols = [f"p_tfidf_{i}" for i in range(p_tfidf.shape[1])] + [
        f"o_tfidf_{i}" for i in range(o_tfidf.shape[1])
    ]
    # Stacks the two 30-column arrays side by side into a (n_matches, 60) DataFrame named
    # p_tfidf_0–p_tfidf_29 and o_tfidf_0–o_tfidf_29.
    tfidf_df = pd.DataFrame(np.hstack([p_tfidf, o_tfidf]), columns=tfidf_cols)

    # Resets both indices so rows align cleanly, then concatenates the 60 text columns onto the right of num_df
    # to build the final feature matrix X.
    X = pd.concat([num_df.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)
    y = matches_df["winner"].values
    return X, y, vectorizer
