"""
Synthetic dataset generator for NeonForge CCG.
Uses only Python standard library so it can run anywhere without dependencies.
Generates:
  - data/cards.json   : Card catalog across patches 1.0, 1.1, 1.2, and 2.0
  - data/decks.json   : Player-constructed decks
  - data/matches.csv  : Historical match outcomes across patches
"""

import csv
import json
import math
import os
import random
from datetime import datetime, timedelta

SEED = 2026
rng = random.Random(SEED)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

ARCHETYPES = {
    "aggro": {
        "templates": [
            "Attack immediately. Deal {x} damage to the opponent.",
            "Haste. When this enters, attack and deal {x} damage.",
            "Quick strike: deal {x} damage to target hero.",
            "Cannot be blocked easily. Attack for +{x} bonus damage.",
        ],
        "cost_range": (1, 4),
        "atk_range": (2, 6),
        "def_range": (1, 3),
    },
    "lifegain": {
        "templates": [
            "Heal {x} life when played. Gain Shield {y}.",
            "Whenever you defend, heal {x} life.",
            "Restore and heal {x} life; draw 1 card if life >= 15.",
            "Taunt. Shield {y}. On death, heal {x} life.",
        ],
        "cost_range": (2, 6),
        "atk_range": (1, 4),
        "def_range": (3, 7),
    },
    "spell_combo": {
        "templates": [
            "Cast a spell to draw {x} cards, then discard 1 card.",
            "Reduce the cost of the next spell you cast by {x}.",
            "Cast a spell: deal {x} damage for each spell played this turn.",
            "Draw {x} cards. If you discard a spell, deal 2 damage.",
        ],
        "cost_range": (1, 5),
        "atk_range": (0, 3),
        "def_range": (1, 4),
    },
    "midrange": {
        "templates": [
            "Summon a 2/2 token. Allies gain +1/+1 when they attack.",
            "Shield {y}. When this survives combat, draw 1 card.",
            "Balanced fighter. Cannot attack on the turn it enters, but gains +2 defense.",
            "Target enemy becomes unhealable this turn. Summon a 1/1 scout.",
        ],
        "cost_range": (3, 7),
        "atk_range": (3, 6),
        "def_range": (3, 6),
    },
    # Introduced in Patch 2.0 to simulate metagame shift & cold-start mechanic
    "overcharge": {
        "templates": [
            "Overcharge {x}: double this card's stats until end of turn.",
            "Overcharge {x}: deal {y} burst damage and draw 1 card.",
            "Overcharge {x}: summon a 4/4 Spark Elemental with Shield 2.",
        ],
        "cost_range": (2, 6),
        "atk_range": (4, 7),
        "def_range": (3, 6),
    },
}

CARD_TYPES = ["Unit", "Spell", "Relic"]
RARITIES = ["Common", "Rare", "Epic", "Legendary"]


def generate_cards():
    cards = []
    card_idx = 1

    patch_schedule = [
        ("1.0", ["aggro", "lifegain", "spell_combo", "midrange"], 12),
        ("1.1", ["aggro", "lifegain", "spell_combo", "midrange"], 3),
        ("1.2", ["aggro", "lifegain", "spell_combo", "midrange"], 3),
        ("2.0", ["overcharge"], 12),
        ("2.0", ["aggro", "lifegain"], 4),
    ]

    for patch, arch_list, per_arch in patch_schedule:
        for arch in arch_list:
            spec = ARCHETYPES[arch]
            for i in range(per_arch):
                cid = f"C{card_idx:03d}"
                cost = rng.randint(*spec["cost_range"])
                atk = rng.randint(*spec["atk_range"])
                defense = rng.randint(*spec["def_range"])
                template = rng.choice(spec["templates"])
                rules_text = template.format(x=rng.randint(2, 5), y=rng.randint(1, 3))
                card_type = "Spell" if "Cast a spell" in rules_text else rng.choice(CARD_TYPES)
                if card_type == "Spell":
                    atk = 0
                    defense = 0

                cards.append(
                    {
                        "card_id": cid,
                        "name": f"{arch.replace('_', ' ').title()} Card {card_idx}",
                        "release_patch": patch,
                        "cost": cost,
                        "attack": atk,
                        "defense": defense,
                        "card_type": card_type,
                        "rarity": rng.choice(RARITIES),
                        "rules_text": rules_text,
                        "true_archetype": arch,  # ground-truth tag for simulation only
                    }
                )
                card_idx += 1

    return cards


def build_decks(cards):
    decks = []
    cards_by_patch_and_arch = {}
    patch_order = ["1.0", "1.1", "1.2", "2.0"]

    for p_idx, patch in enumerate(patch_order):
        allowed_patches = set(patch_order[: p_idx + 1])
        avail = [c for c in cards if c["release_patch"] in allowed_patches]
        by_arch = {}
        for c in avail:
            by_arch.setdefault(c["true_archetype"], []).append(c)
        cards_by_patch_and_arch[patch] = (avail, by_arch)

    deck_id = 1
    patch_deck_counts = {"1.0": 70, "1.1": 60, "1.2": 60, "2.0": 60}
    for patch, count in patch_deck_counts.items():
        avail, by_arch = cards_by_patch_and_arch[patch]
        arch_choices = list(by_arch.keys())
        for _ in range(count):
            primary_arch = rng.choice(arch_choices)
            primary_pool = by_arch[primary_arch]
            # Standard NeonForge deck rule: 40 cards, max 3 copies per card
            deck_cards = []
            # Up to 75% primary archetype cards, remainder flex cards
            primary_target = min(30, len(primary_pool) * 3)
            while len(deck_cards) < primary_target:
                c = rng.choice(primary_pool)
                if deck_cards.count(c["card_id"]) < 3:
                    deck_cards.append(c["card_id"])
            while len(deck_cards) < 40:
                c = rng.choice(avail)
                if deck_cards.count(c["card_id"]) < 3:
                    deck_cards.append(c["card_id"])

            decks.append(
                {
                    "deck_id": f"D{deck_id:04d}",
                    "owner_id": f"P{rng.randint(1, 120):03d}",
                    "patch": patch,
                    "archetype": primary_arch,
                    "cards": deck_cards,
                }
            )
            deck_id += 1

    return decks


# Rock-paper-scissors metagame matrix by patch (concept drift across patches!)
MATCHUP_ADVANTAGE = {
    "1.0": {
        ("aggro", "spell_combo"): 0.65,
        ("spell_combo", "lifegain"): 0.64,
        ("lifegain", "aggro"): 0.66,
        ("midrange", "aggro"): 0.56,
        ("spell_combo", "midrange"): 0.55,
    },
    "1.1": {
        # Aggro nerfed slightly, midrange buffed
        ("aggro", "spell_combo"): 0.57,
        ("spell_combo", "lifegain"): 0.62,
        ("lifegain", "aggro"): 0.68,
        ("midrange", "aggro"): 0.63,
        ("midrange", "lifegain"): 0.58,
    },
    "1.2": {
        # Spell combo dominant
        ("aggro", "spell_combo"): 0.50,
        ("spell_combo", "lifegain"): 0.70,
        ("spell_combo", "midrange"): 0.65,
        ("lifegain", "aggro"): 0.60,
    },
    "2.0": {
        # New Overcharge archetype dominates older decks
        ("overcharge", "aggro"): 0.72,
        ("overcharge", "lifegain"): 0.70,
        ("overcharge", "spell_combo"): 0.66,
        ("overcharge", "midrange"): 0.68,
        ("lifegain", "aggro"): 0.62,
    },
}


def get_base_win_prob(patch, arch_a, arch_b):
    if arch_a == arch_b:
        return 0.5
    table = MATCHUP_ADVANTAGE[patch]
    if (arch_a, arch_b) in table:
        return table[(arch_a, arch_b)]
    if (arch_b, arch_a) in table:
        return 1.0 - table[(arch_b, arch_a)]
    return 0.5


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def generate_matches(decks):
    decks_by_patch = {}
    for d in decks:
        decks_by_patch.setdefault(d["patch"], []).append(d)

    # Assign hidden player skill (MMR)
    player_mmr = {f"P{i:03d}": int(rng.gauss(1500, 250)) for i in range(1, 121)}

    matches = []
    match_id = 1
    patch_dates = {
        "1.0": datetime(2026, 1, 1),
        "1.1": datetime(2026, 3, 1),
        "1.2": datetime(2026, 5, 1),
        "2.0": datetime(2026, 7, 1),
    }
    patch_match_counts = {"1.0": 700, "1.1": 600, "1.2": 600, "2.0": 600}

    for patch, n_matches in patch_match_counts.items():
        start_dt = patch_dates[patch]
        pool = decks_by_patch[patch]
        for _ in range(n_matches):
            d1 = rng.choice(pool)
            d2 = rng.choice(pool)
            p1 = d1["owner_id"]
            p2 = d2["owner_id"]
            if p1 == p2:
                p2 = f"P{rng.randint(1, 120):03d}"

            mmr1 = player_mmr[p1]
            mmr2 = player_mmr[p2]

            base_p = get_base_win_prob(patch, d1["archetype"], d2["archetype"])
            # Combine deck matchup + player skill (MMR difference)
            logit = math.log(base_p / (1.0 - base_p)) + (mmr1 - mmr2) / 350.0
            win_prob = sigmoid(logit)
            winner = 1 if rng.random() < win_prob else 0

            # Post-match stats (correlated with outcome - potential target leakage!)
            turns = rng.randint(4, 9) if d1["archetype"] == "aggro" else rng.randint(6, 15)
            duration_sec = turns * rng.randint(35, 65)
            if winner == 1:
                dmg_dealt = rng.randint(18, 28)
                life_gained = rng.randint(12, 24) if d1["archetype"] == "lifegain" else rng.randint(0, 8)
            else:
                dmg_dealt = rng.randint(4, 16)
                life_gained = rng.randint(4, 14) if d1["archetype"] == "lifegain" else rng.randint(0, 5)

            ts = start_dt + timedelta(seconds=rng.randint(0, 50 * 86400))
            matches.append(
                {
                    "match_id": f"M{match_id:05d}",
                    "timestamp": ts.isoformat(),
                    "patch": patch,
                    "player_id": p1,
                    "opponent_id": p2,
                    "player_deck_id": d1["deck_id"],
                    "opponent_deck_id": d2["deck_id"],
                    "player_rank_mmr": mmr1,
                    "opponent_rank_mmr": mmr2,
                    "turns_played": turns,
                    "match_duration_sec": duration_sec,
                    "player_damage_dealt": dmg_dealt,
                    "player_life_gained": life_gained,
                    "winner": winner,
                }
            )
            match_id += 1

    matches.sort(key=lambda r: r["timestamp"])
    return matches


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    cards = generate_cards()
    decks = build_decks(cards)
    matches = generate_matches(decks)

    # Strip ground-truth simulation label from saved cards.json
    public_cards = [{k: v for k, v in c.items() if k != "true_archetype"} for c in cards]
    with open(os.path.join(DATA_DIR, "cards.json"), "w") as f:
        json.dump(public_cards, f, indent=2)

    with open(os.path.join(DATA_DIR, "decks.json"), "w") as f:
        json.dump(decks, f, indent=2)

    fieldnames = list(matches[0].keys())
    with open(os.path.join(DATA_DIR, "matches.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(matches)

    print(f"Generated {len(public_cards)} cards, {len(decks)} decks, {len(matches)} matches in {DATA_DIR}")


if __name__ == "__main__":
    main()
