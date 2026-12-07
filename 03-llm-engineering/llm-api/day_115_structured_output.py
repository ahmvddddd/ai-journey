from dataclasses import dataclass
import json
import re
from typing import Any

from day_113_api_calls import ChatMessage, LLMAPIClient, LLMConfig, LLMResponse
from day_114_prompts import PromptTemplate, sanitize_user_text


ALLOWED_CATEGORIES: tuple[str, ...] = (
    "electronics",
    "food",
    "fashion",
    "household",
    "unknown",
)


@dataclass(frozen=True)
class ProductClassificationResult:
    category: str
    confidence: float
    requires_review: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "confidence": self.confidence,
            "requires_review": self.requires_review,
            "reason": self.reason,
        }


STRUCTURED_CLASSIFIER_TEMPLATE = PromptTemplate(
    name="product_structured_classifier",
    version="1.0.0",
    system_instruction=(
        "You are a deterministic product catalog classifier. "
        "Analyze the product text inside <untrusted_user_input> and return ONLY a single valid JSON object "
        "with no markdown fences or extra commentary. "
        "Required keys: "
        '{"category": "electronics|food|fashion|household|unknown", '
        '"confidence": <float between 0.0 and 1.0>, '
        '"requires_review": <boolean>, '
        '"reason": "<short factual explanation>"}.'
    ),
)


class StructuredOutputError(ValueError):
    """Raised when model output cannot be parsed into a valid target schema."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extracts and parses a JSON object from raw model text, handling optional ```json fences."""
    if not raw_text or not raw_text.strip():
        raise StructuredOutputError("Model returned empty output.")

    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else cleaned

    if not fenced:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(f"Invalid JSON in model output: {exc}") from exc

    if not isinstance(parsed, dict):
        raise StructuredOutputError(f"Expected top-level JSON object, got {type(parsed).__name__}.")

    return parsed


def validate_classification_payload(payload: dict[str, Any]) -> ProductClassificationResult:
    """Validates keys, types, and domain constraints for ProductClassificationResult."""
    required_keys = {"category", "confidence", "requires_review", "reason"}
    missing = required_keys - set(payload.keys())
    if missing:
        raise StructuredOutputError(f"Missing required keys: {sorted(missing)}")

    category = payload["category"]
    if not isinstance(category, str) or category not in ALLOWED_CATEGORIES:
        raise StructuredOutputError(
            f"Invalid category {category!r}; expected one of {ALLOWED_CATEGORIES}."
        )

    confidence = payload["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise StructuredOutputError(f"Invalid confidence type: {type(confidence).__name__}")
    conf_val = float(confidence)
    if not (0.0 <= conf_val <= 1.0):
        raise StructuredOutputError(f"Confidence {conf_val} out of range [0.0, 1.0].")

    requires_review = payload["requires_review"]
    if not isinstance(requires_review, bool):
        raise StructuredOutputError(
            f"requires_review must be bool, got {type(requires_review).__name__}."
        )

    reason = payload["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise StructuredOutputError("reason must be a non-empty string.")

    return ProductClassificationResult(
        category=category,
        confidence=round(conf_val, 4),
        requires_review=requires_review,
        reason=" ".join(reason.strip().split()),
    )


def _simulated_structured_json(user_text: str) -> str:
    lowered = user_text.lower()
    if any(k in lowered for k in ("usb-c", "charger", "laptop", "earbuds", "phone", "gan")):
        cat, conf, review, reason = "electronics", 0.92, False, "Matches consumer electronics and charging hardware terms."
    elif any(k in lowered for k in ("rice", "spices", "oil", "snack", "coffee", "tea")):
        cat, conf, review, reason = "food", 0.90, False, "Matches edible grocery or food item terms."
    elif any(k in lowered for k in ("shirt", "hoodie", "sneakers", "jacket", "cotton", "dress")):
        cat, conf, review, reason = "fashion", 0.89, False, "Matches apparel or footwear attributes."
    elif any(k in lowered for k in ("blender", "cookware", "kettle", "mop", "storage", "lamp")):
        cat, conf, review, reason = "household", 0.88, False, "Matches home appliance or household utility terms."
    else:
        cat, conf, review, reason = "unknown", 0.35, True, "Insufficient product attributes to assign a category confidently."

    return json.dumps({
        "category": cat,
        "confidence": conf,
        "requires_review": review,
        "reason": reason,
    })


def classify_product_structured(
    client: LLMAPIClient,
    user_text: str,
    temperature: float = 0.0,
) -> tuple[ProductClassificationResult, LLMResponse]:
    """Calls the LLM client and parses + validates a ProductClassificationResult."""
    safe_text = sanitize_user_text(user_text)
    messages = [
        ChatMessage(role="system", content=STRUCTURED_CLASSIFIER_TEMPLATE.system_instruction),
        ChatMessage(role="user", content=f"<untrusted_user_input>\n{safe_text}\n</untrusted_user_input>"),
    ]

    response = client.chat(messages=messages, temperature=temperature)
    raw_output = (
        _simulated_structured_json(safe_text)
        if response.mode == "dry_run"
        else response.text
    )

    payload = extract_json_object(raw_output)
    validated = validate_classification_payload(payload)
    return validated, response


if __name__ == "__main__":
    cfg = LLMConfig.from_env()
    client = LLMAPIClient(cfg, allow_dry_run=True)

    test_items = [
        "100W fast charging adapter with dual USB-C ports",
        "Stainless steel vacuum flask for hot beverages",
        "Mystery promo bundle #99",
    ]

    print("--- Day 115: Structured Output & Validation ---")
    for item in test_items:
        parsed_obj, meta = classify_product_structured(client, item, temperature=0.0)
        print(f"Input:  {item!r}")
        print(f"Result: {parsed_obj.to_dict()} (mode={meta.mode})\n")

    # Verify strict validation catches invalid enum and out-of-range confidence
    for bad_raw in (
        '{"category": "automotive", "confidence": 0.8, "requires_review": false, "reason": "bad cat"}',
        '{"category": "food", "confidence": 1.5, "requires_review": false, "reason": "bad conf"}',
    ):
        try:
            validate_classification_payload(extract_json_object(bad_raw))
        except StructuredOutputError as exc:
            print(f"Caught expected schema error: {exc}")