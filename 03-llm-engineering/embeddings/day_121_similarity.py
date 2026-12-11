from dataclasses import dataclass
import math
from typing import Literal

from day_120_what_embeddings_represent import (
    ConceptSpaceEncoder,
    RepresentationItem,
    cosine_sim,
    euclidean_distance,
    l2_norm,
    normalize_l2,
)


MetricName = Literal["cosine", "dot", "l2"]


@dataclass(frozen=True)
class SimilarityScore:
    item_id: str
    text: str
    norm: float
    dot: float
    cosine: float
    l2_dist: float


def dot_product(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Dimension mismatch: {len(vec_a)} vs {len(vec_b)}")
    return sum(a * b for a, b in zip(vec_a, vec_b))


def score_candidates(
    query_vec: list[float],
    items: list[RepresentationItem],
    item_vecs: list[list[float]],
    sort_by: MetricName = "cosine",
) -> list[SimilarityScore]:
    """Scores and ranks candidates using cosine, dot product, or L2 distance."""
    if len(items) != len(item_vecs):
        raise ValueError("items and item_vecs must have matching length.")

    results: list[SimilarityScore] = []
    for item, vec in zip(items, item_vecs):
        results.append(
            SimilarityScore(
                item_id=item.item_id,
                text=item.text,
                norm=round(l2_norm(vec), 4),
                dot=round(dot_product(query_vec, vec), 4),
                cosine=round(cosine_sim(query_vec, vec), 4),
                l2_dist=round(euclidean_distance(query_vec, vec), 4),
            )
        )

    if sort_by == "cosine":
        results.sort(key=lambda r: (-r.cosine, r.item_id))
    elif sort_by == "dot":
        results.sort(key=lambda r: (-r.dot, r.item_id))
    elif sort_by == "l2":
        results.sort(key=lambda r: (r.l2_dist, r.item_id))
    else:
        raise ValueError(f"Unsupported metric: {sort_by!r}")

    return results


def verify_unit_norm_identities(vec_a: list[float], vec_b: list[float], tol: float = 1e-6) -> dict[str, float | bool]:
    """Verifies dot(u, v) == cos(u, v) and ||u - v||^2 == 2 - 2*cos(u, v) on unit vectors."""
    u = normalize_l2(vec_a)
    v = normalize_l2(vec_b)

    dp = dot_product(u, v)
    cs = cosine_sim(u, v)
    l2_sq = euclidean_distance(u, v) ** 2
    expected_l2_sq = 2.0 - 2.0 * cs

    dot_cos_diff = abs(dp - cs)
    l2_identity_diff = abs(l2_sq - expected_l2_sq)

    return {
        "dot_vs_cos_diff": round(dot_cos_diff, 9),
        "l2_sq_vs_formula_diff": round(l2_identity_diff, 9),
        "identities_hold": (dot_cos_diff <= tol) and (l2_identity_diff <= tol),
    }


if __name__ == "__main__":
    encoder = ConceptSpaceEncoder(dim=24, residual_scale=0.15)

    catalog = [
        RepresentationItem("doc_concise_match", "65W GaN USB-C charger"),
        RepresentationItem(
            "doc_verbose_partial",
            "charger adapter power power power power kitchen home storage cookware",
        ),
        RepresentationItem("doc_unrelated", "cotton shirt running sneakers fashion"),
    ]
    query_text = "65W GaN USB-C charger"

    # 1. Unnormalized vectors: verbose keyword repetition inflates L2 norm and dot product
    raw_query = encoder.encode(query_text, unit_norm=False)
    raw_docs = [encoder.encode(item.text, unit_norm=False) for item in catalog]

    by_dot_raw = score_candidates(raw_query, catalog, raw_docs, sort_by="dot")
    by_cos_raw = score_candidates(raw_query, catalog, raw_docs, sort_by="cosine")

    # 2. Unit-normalized vectors: dot, cosine, and L2 produce identical rankings
    unit_query = normalize_l2(raw_query)
    unit_docs = [normalize_l2(v) for v in raw_docs]

    rank_cos_unit = [r.item_id for r in score_candidates(unit_query, catalog, unit_docs, sort_by="cosine")]
    rank_dot_unit = [r.item_id for r in score_candidates(unit_query, catalog, unit_docs, sort_by="dot")]
    rank_l2_unit = [r.item_id for r in score_candidates(unit_query, catalog, unit_docs, sort_by="l2")]

    identity_check = verify_unit_norm_identities(raw_query, raw_docs[0])

    print("--- Day 121: Vector Similarity Metrics ---")
    print(f"Query: {query_text!r}\n")

    print("Unnormalized Ranking by Dot Product (norm-sensitive):")
    for row in by_dot_raw:
        print(f"  {row.item_id:20s} | norm={row.norm:6.3f} | dot={row.dot:7.4f} | cos={row.cosine:7.4f} | l2={row.l2_dist:7.4f}")

    print("\nUnnormalized Ranking by Cosine Similarity (direction-only):")
    for row in by_cos_raw:
        print(f"  {row.item_id:20s} | norm={row.norm:6.3f} | dot={row.dot:7.4f} | cos={row.cosine:7.4f} | l2={row.l2_dist:7.4f}")

    print("\nUnit-Normalized Ranking Order Check:")
    print(f"  cosine rank: {rank_cos_unit}")
    print(f"  dot rank:    {rank_dot_unit}")
    print(f"  l2 rank:     {rank_l2_unit}")
    print(f"  Unit identity check: {identity_check}")