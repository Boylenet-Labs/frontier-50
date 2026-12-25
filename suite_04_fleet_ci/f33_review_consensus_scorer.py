"""Idea #33: Cross-family review consensus & mutation-kill scorer.

Computes exact Cohen's kappa (paired raters), Fleiss' kappa (multi-rater),
cross-family disagreement matrix, mutation-kill effectiveness, unique kills,
leave-one-family-out marginal ensemble gain, and correlated blindspot risk.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f33_review_consensus_scorer",
    "name": "Cross-Family Review Consensus & Mutation-Kill Scorer",
    "category": "Distributed Agent Fleet & Governance",
    "summary": (
        "Scores cross-family review agreement via Cohen's and Fleiss' kappa, "
        "pairwise disagreement, mutation-kill diversity, marginal ensemble gain, "
        "and correlated blindspot risk."
    ),
    "status": "VERIFIED",
}


def cohens_kappa(rater_a: list[str], rater_b: list[str]) -> dict[str, Any]:
    """Compute Cohen's kappa for two aligned categorical rating sequences."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("rater_a and rater_b must be non-empty and equal length")

    n = len(rater_a)
    po = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / n
    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    categories = sorted(set(counts_a) | set(counts_b))
    pe = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)

    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if abs(1.0 - po) < 1e-12 else 0.0
        degenerate = True
    else:
        kappa = (po - pe) / (1.0 - pe)
        degenerate = False

    return {
        "kappa": round(kappa, 4),
        "observed_agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "prevalence_degenerate": degenerate,
        "n_items": n,
    }


def fleiss_kappa(ratings_by_item: list[list[str]]) -> dict[str, Any]:
    """Compute Fleiss' kappa across N items rated by n >= 2 raters each."""
    if not ratings_by_item:
        raise ValueError("ratings_by_item must be non-empty")
    n_items = len(ratings_by_item)
    n_raters = len(ratings_by_item[0])
    if n_raters < 2:
        raise ValueError("Fleiss' kappa requires at least 2 raters per item")
    if any(len(row) != n_raters for row in ratings_by_item):
        raise ValueError("Every item must have the same number of ratings")

    categories = sorted({label for row in ratings_by_item for label in row})
    if not categories:
        raise ValueError("No ratings provided")

    cat_totals: Counter[str] = Counter()
    item_agreements: list[float] = []
    for row in ratings_by_item:
        counts = Counter(row)
        cat_totals.update(counts)
        p_i = (
            sum(c * (c - 1) for c in counts.values()) / (n_raters * (n_raters - 1))
        )
        item_agreements.append(p_i)

    p_bar = sum(item_agreements) / n_items
    total_ratings = n_items * n_raters
    p_e = sum((cat_totals[c] / total_ratings) ** 2 for c in categories)

    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(1.0 - p_bar) < 1e-12 else 0.0
        degenerate = True
    else:
        kappa = (p_bar - p_e) / (1.0 - p_e)
        degenerate = False

    return {
        "kappa": round(kappa, 4),
        "observed_agreement": round(p_bar, 4),
        "expected_agreement": round(p_e, 4),
        "prevalence_degenerate": degenerate,
        "n_items": n_items,
        "n_raters": n_raters,
    }


def score_cross_family_reviews(
    family_verdicts: dict[str, list[str]],
    mutation_kills: dict[str, set[str]],
    total_mutants: int,
) -> dict[str, Any]:
    """Combine verdict agreement and mutation-kill diversity across model families."""
    if len(family_verdicts) < 2:
        raise ValueError("Need at least 2 model families for cross-family scoring")
    if total_mutants <= 0:
        raise ValueError("total_mutants must be positive")

    families = sorted(family_verdicts)
    n_items = len(family_verdicts[families[0]])
    if n_items == 0 or any(len(family_verdicts[f]) != n_items for f in families):
        raise ValueError("All families must provide equal non-empty verdict lists")

    # Pairwise Cohen's kappa and disagreement matrix.
    pairwise_kappa: dict[str, float] = {}
    pairwise_disagreement: dict[str, float] = {}
    for i, fa in enumerate(families):
        for fb in families[i + 1 :]:
            pair_key = f"{fa}__vs__{fb}"
            va = family_verdicts[fa]
            vb = family_verdicts[fb]
            pairwise_kappa[pair_key] = cohens_kappa(va, vb)["kappa"]
            disagree = sum(1 for a, b in zip(va, vb, strict=True) if a != b) / n_items
            pairwise_disagreement[pair_key] = round(disagree, 4)

    items_matrix = [[family_verdicts[f][idx] for f in families] for idx in range(n_items)]
    fleiss = fleiss_kappa(items_matrix)

    # Mutation-kill analysis across families.
    all_killed: set[str] = set()
    for f in families:
        all_killed |= mutation_kills.get(f, set())
    if len(all_killed) > total_mutants:
        raise ValueError(
            f"Unique killed mutants ({len(all_killed)}) exceeds total_mutants ({total_mutants})"
        )

    ensemble_kill_rate = len(all_killed) / total_mutants
    per_family_mutation: dict[str, dict[str, Any]] = {}
    for f in families:
        kills = mutation_kills.get(f, set())
        others: set[str] = set()
        for other in families:
            if other != f:
                others |= mutation_kills.get(other, set())
        unique = kills - others
        marginal_drop = (len(all_killed) - len(others)) / total_mutants
        per_family_mutation[f] = {
            "killed": len(kills),
            "kill_rate": round(len(kills) / total_mutants, 4),
            "unique_kills": len(unique),
            "unique_mutant_ids": sorted(unique),
            "marginal_ensemble_gain": round(marginal_drop, 4),
        }

    # Pairwise Jaccard distance between killed-mutant sets (complementarity index).
    jaccard_distances: dict[str, float] = {}
    for i, fa in enumerate(families):
        for fb in families[i + 1 :]:
            ka = mutation_kills.get(fa, set())
            kb = mutation_kills.get(fb, set())
            union = ka | kb
            dist = 1.0 - (len(ka & kb) / len(union)) if union else 0.0
            jaccard_distances[f"{fa}__vs__{fb}"] = round(dist, 4)

    mean_disagreement = (
        sum(pairwise_disagreement.values()) / len(pairwise_disagreement)
        if pairwise_disagreement
        else 0.0
    )
    # High blindspot risk when reviewers strongly agree yet miss many mutants.
    blindspot_risk = round((1.0 - mean_disagreement) * (1.0 - ensemble_kill_rate), 4)

    return {
        "families": families,
        "fleiss_kappa": fleiss,
        "pairwise_cohens_kappa": pairwise_kappa,
        "pairwise_disagreement": pairwise_disagreement,
        "mean_disagreement": round(mean_disagreement, 4),
        "total_mutants": total_mutants,
        "ensemble_killed": len(all_killed),
        "ensemble_kill_rate": round(ensemble_kill_rate, 4),
        "per_family_mutation": per_family_mutation,
        "mutation_jaccard_distance": jaccard_distances,
        "correlated_blindspot_risk": blindspot_risk,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic offline cross-family review & mutation-kill demo."""
    family_verdicts = {
        "family_alpha": ["PASS", "FAIL", "PASS", "FAIL", "PASS", "PASS", "FAIL", "PASS"],
        "family_beta": ["PASS", "FAIL", "FAIL", "FAIL", "PASS", "PASS", "FAIL", "PASS"],
        "family_gamma": ["FAIL", "FAIL", "PASS", "PASS", "PASS", "PASS", "FAIL", "PASS"],
    }
    mutation_kills = {
        "family_alpha": {"m1", "m2", "m3", "m4", "m5", "m6"},
        "family_beta": {"m2", "m3", "m5", "m7", "m8"},
        "family_gamma": {"m1", "m4", "m6", "m9"},
    }
    return {
        "module": MODULE_META["id"],
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        **score_cross_family_reviews(family_verdicts, mutation_kills, total_mutants=10),
    }
