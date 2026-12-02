"""Basic smoke tests for NeonForge matchup predictor."""

from src.config import CARDS_PATH
from src.features import extract_deck_features, load_card_catalog


def test_extract_deck_features_basic():
    catalog = load_card_catalog(CARDS_PATH)
    sample_cards = list(catalog.keys())[:10]
    feats, text = extract_deck_features(sample_cards, catalog)

    assert "avg_cost" in feats
    assert feats["avg_cost"] >= 0
    assert isinstance(text, str)
