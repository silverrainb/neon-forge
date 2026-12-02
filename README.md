# NeonForge CCG - Matchup Win-Rate Predictor

Prototype ML pipeline and prediction API for **NeonForge**, our collectible card game. Given a player's deck and an opponent's deck, the model predicts the probability that the player's deck wins the match and infers the deck's primary strategy.

## Project Layout

```
neon-forge/
├── data/                   # Generated card catalog, decks, and match logs (created by scripts/generate_data.py)
├── docs/                   # EDA charts embedded in README.md
├── models/                 # Saved model artifacts (created by train.py)
├── scripts/
│   └── generate_data.py    # Synthetic CCG dataset generator (stdlib only)
├── src/
│   ├── config.py           # Paths, keywords, and hyperparameters
│   ├── features.py         # Deck & match feature engineering
│   ├── train.py            # Model training and evaluation script
│   └── serve.py            # FastAPI inference service
├── tests/
│   └── test_smoke.py       # Basic sanity tests
└── requirements.txt
```

## Quickstart

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. (Optional) Regenerate the synthetic dataset (pre-generated data is already in `data/`):
   ```bash
   python3 scripts/generate_data.py
   ```

3. Train the model:
   ```bash
   python3 -m src.train
   ```

4. Start the prediction API:
   ```bash
   uvicorn src.serve:app --reload --port 8000
   ```

5. Test a prediction:
   ```bash
   curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{
       "player_cards": ["C001", "C001", "C002", "C003", "C004", "C005"],
       "opponent_cards": ["C010", "C010", "C011", "C012", "C013", "C014"]
     }'
   ```

## Dataset EDA & Distribution Snapshot

Summary statistics and charts for the pre-generated dataset in `data/` (`SEED = 2026`):

![Metagame Drift: Archetype Win Rate Across Patches](docs/metagame_drift.svg)

![NeonForge Dataset Distributions & Leakage Signal](docs/eda_distributions.svg)

### 1. Card Catalog (`data/cards.json` - 92 cards)

| Dimension | Breakdown / Distribution |
| :--- | :--- |
| **By Release Patch** | `1.0`: 48 · `1.1`: 12 · `1.2`: 12 · `2.0`: 20 |
| **By Card Type** | `Spell`: 40 (43.5%) · `Relic`: 38 (41.3%) · `Unit`: 14 (15.2%) |
| **By Rarity** | `Rare`: 27 · `Epic`: 26 · `Common`: 21 · `Legendary`: 18 |
| **Mana Cost (1–7)** | Mean `3.78`, Median `4.0` - counts: `{1: 9, 2: 8, 3: 20, 4: 29, 5: 13, 6: 9, 7: 4}` |
| **Attack / Defense** | `attack`: min `0`, mean `2.09`, median `1.0`, max `7` · `defense`: min `0`, mean `2.05`, median `1.5`, max `7` (Spells have `0/0`) |

### 2. Player Decks (`data/decks.json` - 250 decks, 108 unique owners)

| Dimension | Breakdown / Distribution |
| :--- | :--- |
| **By Patch** | `1.0`: 70 · `1.1`: 60 · `1.2`: 60 · `2.0`: 60 |
| **By Archetype** | `midrange`: 72 · `aggro`: 68 · `spell_combo`: 53 · `lifegain`: 50 · `overcharge`: 7 (Patch `2.0` only) |
| **Deck Composition** | Strictly `40` cards per deck (max 3 copies/card); unique cards per deck: `18–28` (mean `22.2`) |

### 3. Match Logs (`data/matches.csv` - 2,500 matches, `2026-01-01` to `2026-08-19`)

* **Volume & Balance:** `1.0`: 700 · `1.1`: 600 · `1.2`: 600 · `2.0`: 600 matches across 111 active players; overall `winner == 1` rate is `52.1%` (`1,302 / 2,500`).
* **Numeric Ranges:**
  * `player_rank_mmr`: `910–2,032` (mean `1,521.1`, median `1,520.0`)
  * `turns_played`: `4–15` (mean `9.3`, median `9.0`) · `match_duration_sec`: `144–975s` (mean `464.3s`)
  * `player_damage_dealt`: `4–28` (mean `16.9`) · `player_life_gained`: `0–24` (mean `5.4`)

#### Metagame Drift Across Patches (Player Deck Win Rate)

| Patch | `aggro` | `lifegain` | `spell_combo` | `midrange` | `overcharge` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1.0** | 47.4% (n=133) | 64.8% (n=108) | 55.4% (n=166) | 54.9% (n=293) | - |
| **1.1** | 49.7% (n=183) | 48.8% (n=125) | 53.6% (n=181) | 58.6% (n=111) | - |
| **1.2** | 45.0% (n=171) | 50.5% (n=182) | 61.3% (n=80) | 46.1% (n=167) | - |
| **2.0** | 51.3% (n=189) | 36.2% (n=80) | 47.1% (n=102) | 58.0% (n=150) | 58.2% (n=79) |

#### Notable Data Signal (Leakage Verification)

* `player_damage_dealt` separates outcomes with **zero overlap**: `winner == 1` ranges `18–28` (mean `23.0`) vs. `winner == 0` ranging `4–16` (mean `10.2`), illustrating why post-match features inflate offline accuracy while collapsing at serving time.

## Interview Instructions

Treat `src/` and `tests/` as a pull request from an MLE preparing to productionize this model. Review the code and take notes on:
- Analytical & ML flaws (leakage, evaluation, drift, symmetry, confounding)
- Training-serving skew & production reliability risks
- Software engineering anti-patterns
- MDLC & metagame lifecycle gaps
