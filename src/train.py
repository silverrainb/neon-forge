"""Training pipeline for the NeonForge deck matchup win-rate predictor."""

import os
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    CARDS_PATH,
    DECKS_PATH,
    MATCHES_PATH,
    MAX_DEPTH,
    MODEL_PATH,
    N_ESTIMATORS,
    RANDOM_SEED,
    SCALER_PATH,
    TEST_SIZE,
    VECTORIZER_PATH,
)
from src.features import build_training_dataset, load_card_catalog, load_decks


def train():
    print("Loading data...")
    card_catalog = load_card_catalog(CARDS_PATH)
    decks_by_id = load_decks(DECKS_PATH)
    # TODO pd.read_csv(MATCHES_PATH) feeds all raw rows into build_training_dataset with
    #  no queue/concede filter or went_first column.
    #  Sr Eng: Filter out non-ranked queues, bot games, and turn-1
    #  disconnects/concedes before training; request went_first in the match-log schema.
    #  Principal Eng: Define a clean, curated "ML-ready competitive matches" upstream table with
    #  automated data-quality checks (missingness, turn-count bounds, queue mix).
    matches_df = pd.read_csv(MATCHES_PATH)

    print(f"Loaded {len(matches_df)} matches across patches: {matches_df['patch'].unique().tolist()}")

    X, y, vectorizer = build_training_dataset(matches_df, decks_by_id, card_catalog)
    # TODO Fits StandardScaler before split and trains a 200-tree RandomForestClassifier
    #  with 60 TF-IDF features evaluated only on accuracy_score.
    #  Sr Eng: Fit all preprocessing inside a sklearn.pipeline.Pipeline strictly on X_train, drop unnecessary
    #  StandardScaler for trees, benchmark against a simple regularized logistic regression baseline, and evaluate
    #  Log Loss, Brier score, ROC-AUC, calibration, and mirror-match symmetry.
    #  Principal Eng: Tie model complexity to online
    #  product lift (A/B tested with cluster/region designs to avoid multiplayer spillover) and
    #  ensure the maintenance/latency cost pays for itself over simpler interpretable baselines.
    # Normalize features before training
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # TODO Random row-level train_test_split leaks repeated
    #  player_ids and deck_ids across splits and over-weights heavy grinders.
    #  Sr Eng: Drop full-dataset deck_win_rates (target leakage); switch to a chronological patch split
    #  (1.0–1.1 train, 1.2 val, 2.0 test) plus GroupKFold by deck_id/player_id.
    #  Principal Eng: Weight samples inversely by per-player/deck match frequency (or cap matches per player-deck)
    #  and compute any historical priors strictly point-in-time via a feature store.
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    print(f"Training RandomForest on {len(X_train)} samples with {X.shape[1]} features...")
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test Accuracy: {acc:.4f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"Saved model artifacts to {os.path.dirname(MODEL_PATH)}/")


if __name__ == "__main__":
    train()
