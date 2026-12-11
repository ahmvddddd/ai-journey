from dataclasses import dataclass
import math

from day_120_what_embeddings_represent import ConceptSpaceEncoder, RepresentationItem, l2_norm


@dataclass(frozen=True)
class CosineMatch:
    item_id: str
    text: str
    score: float


def safe_cosine_similarity(
    vec_a: list[float],
    vec_b: list[float],
    eps: float = 1e-12,
) -> float:
    """
    Computes cosine similarity in [-1.0, 1.0] safely for two equal-length vectors.
    Returns 0.0 if either vector has near-zero norm.
    """
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector length mismatch: {len(vec_a)} vs {len(vec_b)}")
    if not vec_a:
        raise ValueError("Vectors must not be empty.")

    norm_a = l2_norm(vec_a)
    norm_b = l2_norm(vec_b)
    if norm_a <= eps or norm_b <= eps:
        return 0.0

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    raw_cos = dot / (norm_a * norm_b)
    return max(-1.0, min(1.0, raw_cos))


def batch_cosine_similarities(
    query_vec: list[float],
    corpus_vecs: list[list[float]],
    eps: float = 1e-12,
) -> list[float]:
    """Computes cosine similarity between one query vector and every vector in corpus_vecs."""
    if not query_vec:
        raise ValueError("query_vec must not be empty.")

    q_norm = l2_norm(query_vec)
    if q_norm <= eps:
        return [0.0 for _ in corpus_vecs]

    q_unit = [x / q_norm for x in query_vec]
    scores: list[float] = []

    for doc_vec in corpus_vecs:
        if len(doc_vec) != len(query_vec):
            raise ValueError(
                f"Corpus vector length {len(doc_vec)} does not match query length {len(query_vec)}."
            )
        d_norm = l2_norm(doc_vec)
        if d_norm <= eps:
            scores.append(0.0)
            continue
        dot = sum(q_i * (d_i / d_norm) for q_i, d_i in zip(q_unit, doc_vec))
        scores.append(max(-1.0, min(1.0, dot)))

    return scores


def search_by_cosine(
    query_vec: list[float],
    items: list[RepresentationItem],
    item_vecs: list[list[float]],
    top_k: int = 3,
    min_score: float = -1.0,
) -> list[CosineMatch]:
    """Ranks items by descending cosine similarity with optional minimum score cutoff."""
    if len(items) != len(item_vecs):
        raise ValueError("items and item_vecs must have matching length.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    scores = batch_cosine_similarities(query_vec, item_vecs)
    paired = [
        CosineMatch(
            item_id=item.item_id,
            text=item.text,
            score=round(score, 4),
        )
        for item, score in zip(items, scores)
        if score >= min_score
    ]
    paired.sort(key=lambda m: (-m.score, m.item_id))
    return paired[:top_k]


if __name__ == "__main__":
    encoder = ConceptSpaceEncoder(dim=24, residual_scale=0.15)

    docs = [
        RepresentationItem("p1", "65W GaN USB-C charger with fast power delivery"),
        RepresentationItem("p2", "Wireless Bluetooth earbuds and audio charging case"),
        RepresentationItem("p3", "5kg jasmine rice and organic cooking spices"),
        RepresentationItem("p4", "Lightweight running sneakers and cotton jacket"),
    ]
    doc_vecs = [encoder.encode(d.text, unit_norm=True) for d in docs]

    query = "fast USB-C power charger"
    q_vec = encoder.encode(query, unit_norm=True)

    top_matches = search_by_cosine(q_vec, docs, doc_vecs, top_k=3, min_score=0.0)

    # Edge-case verification: identical vector -> ~1.0, opposite vector -> -1.0, zero vector -> 0.0
    self_sim = safe_cosine_similarity(q_vec, list(q_vec))
    opposite_sim = safe_cosine_similarity(q_vec, [-x for x in q_vec])
    zero_sim = safe_cosine_similarity(q_vec, [0.0] * len(q_vec))

    print("--- Day 122: Cosine Similarity ---")
    print(f"Query: {query!r}\n")
    print("Top Cosine Matches (min_score=0.0):")
    for match in top_matches:
        print(f"  {match.item_id:4s} | score={match.score:7.4f} | {match.text}")

    print("\nEdge-Case Checks:")
    print(f"  Identical vector similarity: {self_sim:.6f}")
    print(f"  Opposite vector similarity:  {opposite_sim:.6f}")
    print(f"  Zero vector similarity:      {zero_sim:.6f}")