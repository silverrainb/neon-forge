"""Configuration constants for NeonForge matchup predictor."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CARDS_PATH = str(BASE_DIR / "data" / "cards.json")
DECKS_PATH = str(BASE_DIR / "data" / "decks.json")
MATCHES_PATH = str(BASE_DIR / "data" / "matches.csv")

MODEL_PATH = str(BASE_DIR / "models" / "matchup_model.pkl")
SCALER_PATH = str(BASE_DIR / "models" / "scaler.pkl")
VECTORIZER_PATH = str(BASE_DIR / "models" / "tfidf.pkl")

# Keywords extracted from card rules text to capture deck strategy
# TODO MECHANIC_KEYWORDS is hardcoded, load_card_catalog keys only on card_id
#  (not (card_id, patch)), and unseen cards zero out.
#  Sr Eng: Key card lookups by (card_id, patch) for historical
#  training, flag unknown cards explicitly (unknown_card_count, low-confidence flag) instead of zeroing stats,
#  and drop stop_words="english" + add ngram_range=(1, 2).
#  Principal Eng: Establish a schema contract with Game Data exposing structured mechanic tags
#  per patch snapshot, plus pretrained card-text embeddings and
#  a Day-0/Day-1/Day-7 patch-rollout playbook (uncertainty flags -> shadow retrain -> canary).
MECHANIC_KEYWORDS = ["attack", "heal", "spell", "discard", "draw", "shield", "summon"]

# Model hyperparameters
RANDOM_SEED = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 200
MAX_DEPTH = 12
