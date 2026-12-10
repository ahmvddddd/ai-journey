from dataclasses import dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class RepresentationItem:
    item_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def normalize_l2(vec: list[float], eps: float = 1e-8) -> list[float]:
    norm = l2_norm(vec)
    denom = max(norm, eps)
    return [x / denom for x in vec]


def euclidean_distance(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Dimension mismatch: {len(vec_a)} vs {len(vec_b)}")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec_a, vec_b)))


def cosine_sim(vec_a: list[float], vec_b: list[float], eps: float = 1e-8) -> float:
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Dimension mismatch: {len(vec_a)} vs {len(vec_b)}")
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    denom = max(l2_norm(vec_a) * l2_norm(vec_b), eps)
    return dot / denom


class ConceptSpaceEncoder:
    """
    Deterministic multi-axis encoder that illustrates how semantic axes and
    hash-projected residual dimensions combine into a fixed-width embedding vector.
    """

    SEMANTIC_AXES: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("power_charging", ("charger", "usb-c", "gan", "watt", "battery", "adapter", "power")),
        ("audio_mobile", ("earbuds", "headphones", "wireless", "bluetooth", "phone", "audio")),
        ("kitchen_home", ("blender", "kettle", "cookware", "kitchen", "storage", "household", "home")),
        ("apparel_foot", ("sneakers", "running", "jacket", "cotton", "shirt", "fashion", "wear")),
        ("food_grocery", ("rice", "spices", "oil", "snack", "coffee", "tea", "grocery", "food")),
    )

    def __init__(self, dim: int = 24, residual_scale: float = 0.15):
        if dim < len(self.SEMANTIC_AXES):
            raise ValueError(f"dim ({dim}) must be >= number of semantic axes ({len(self.SEMANTIC_AXES)}).")
        self.dim = dim
        self.residual_scale = residual_scale

    def encode(self, text: str, unit_norm: bool = True) -> list[float]:
        tokens = [tok.strip(".,!?;:()[]{}\"'").lower() for tok in text.split() if tok.strip()]
        vec = [0.0] * self.dim

        # Populate primary semantic axes from token matches
        for axis_idx, (_, keywords) in enumerate(self.SEMANTIC_AXES):
            matches = sum(1 for tok in tokens if tok in keywords)
            if matches > 0:
                vec[axis_idx] = float(matches)

        # Populate deterministic residual coordinates across remaining dimensions
        residual_start = len(self.SEMANTIC_AXES)
        for tok in tokens:
            h = 2166136261
            for ch in tok.encode("utf-8"):
                h ^= ch
                h = (h * 16777619) & 0xFFFFFFFF
            slot = residual_start + (h % (self.dim - residual_start))
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[slot] += sign * self.residual_scale

        if unit_norm:
            return normalize_l2(vec)
        return vec


def summarize_vector(item: RepresentationItem, vec: list[float], top_dims: int = 5) -> dict[str, Any]:
    indexed = sorted(enumerate(vec), key=lambda pair: abs(pair[1]), reverse=True)
    dominant = [(idx, round(val, 4)) for idx, val in indexed[:top_dims]]
    return {
        "item_id": item.item_id,
        "dim": len(vec),
        "l2_norm": round(l2_norm(vec), 4),
        "dominant_coords": dominant,
        "metadata": item.metadata,
    }


if __name__ == "__main__":
    encoder = ConceptSpaceEncoder(dim=24, residual_scale=0.15)

    items = [
        RepresentationItem(
            item_id="item_1",
            text="65W GaN USB-C fast power charger",
            metadata={"sku": "SKU-ELEC-101", "category": "electronics"},
        ),
        RepresentationItem(
            item_id="item_2",
            text="USB-C power adapter for laptop charging",
            metadata={"sku": "SKU-ELEC-102", "category": "electronics"},
        ),
        RepresentationItem(
            item_id="item_3",
            text="5kg jasmine rice and kitchen spices",
            metadata={"sku": "SKU-FOOD-204", "category": "food"},
        ),
    ]

    vectors = {it.item_id: encoder.encode(it.text, unit_norm=True) for it in items}

    print("--- Day 120: What Embeddings Represent ---")
    for it in items:
        info = summarize_vector(it, vectors[it.item_id], top_dims=4)
        print(f"Item: {it.text!r} -> {info}")

    sim_related = cosine_sim(vectors["item_1"], vectors["item_2"])
    dist_related = euclidean_distance(vectors["item_1"], vectors["item_2"])
    sim_unrelated = cosine_sim(vectors["item_1"], vectors["item_3"])
    dist_unrelated = euclidean_distance(vectors["item_1"], vectors["item_3"])

    print("\nPairwise Geometry:")
    print(f"  item_1 vs item_2 (same domain):   cosine={sim_related:.4f}, l2_dist={dist_related:.4f}")
    print(f"  item_1 vs item_3 (cross domain):  cosine={sim_unrelated:.4f}, l2_dist={dist_unrelated:.4f}")