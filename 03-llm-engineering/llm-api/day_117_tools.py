from collections.abc import Callable
from dataclasses import dataclass, field
import json
from typing import Any

from day_113_api_calls import ChatMessage, LLMAPIClient, LLMConfig, LLMResponse
from day_115_structured_output import StructuredOutputError, extract_json_object


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


@dataclass
class ToolCallRequest:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolExecutionResult:
    call_id: str
    name: str
    ok: bool
    output: dict[str, Any]
    error: str | None = None

    def to_tool_message_content(self) -> str:
        payload = {"ok": self.ok, "result": self.output} if self.ok else {"ok": False, "error": self.error}
        return json.dumps(payload)


@dataclass
class ToolLoopSummary:
    final_text: str
    steps_used: int
    tool_executions: list[ToolExecutionResult] = field(default_factory=list)
    responses: list[LLMResponse] = field(default_factory=list)
    mode: str = "dry_run"


class ToolExecutionError(ValueError):
    """Raised when a tool call references an unknown tool or invalid arguments."""


class ToolRegistry:
    """Allow-listed registry that validates arguments and executes registered tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or not spec.name.isidentifier():
            raise ValueError(f"Tool name must be a valid identifier, got {spec.name!r}.")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise ToolExecutionError(f"Tool {name!r} is not registered or not allow-listed.")
        return self._tools[name]

    def openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self._tools.values()]

    @staticmethod
    def _validate_args(schema: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ToolExecutionError(f"Tool arguments must be an object, got {type(args).__name__}.")

        props: dict[str, Any] = schema.get("properties", {})
        required: list[str] = schema.get("required", [])
        additional_allowed: bool = bool(schema.get("additionalProperties", False))

        missing = [k for k in required if k not in args]
        if missing:
            raise ToolExecutionError(f"Missing required tool arguments: {missing}")

        if not additional_allowed:
            unknown = [k for k in args.keys() if k not in props]
            if unknown:
                raise ToolExecutionError(f"Unexpected tool arguments: {unknown}")

        validated: dict[str, Any] = {}
        for key, val in args.items():
            prop_schema = props.get(key, {})
            expected_type = prop_schema.get("type")

            if expected_type == "string":
                if not isinstance(val, str):
                    raise ToolExecutionError(f"Argument {key!r} must be a string.")
                enum_vals = prop_schema.get("enum")
                if enum_vals is not None and val not in enum_vals:
                    raise ToolExecutionError(f"Argument {key!r} value {val!r} not in {enum_vals}.")
                validated[key] = val
            elif expected_type == "integer":
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ToolExecutionError(f"Argument {key!r} must be an integer.")
                if "minimum" in prop_schema and val < prop_schema["minimum"]:
                    raise ToolExecutionError(f"Argument {key!r} must be >= {prop_schema['minimum']}.")
                if "maximum" in prop_schema and val > prop_schema["maximum"]:
                    raise ToolExecutionError(f"Argument {key!r} must be <= {prop_schema['maximum']}.")
                validated[key] = val
            elif expected_type == "number":
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ToolExecutionError(f"Argument {key!r} must be a number.")
                validated[key] = float(val)
            elif expected_type == "boolean":
                if not isinstance(val, bool):
                    raise ToolExecutionError(f"Argument {key!r} must be a boolean.")
                validated[key] = val
            else:
                validated[key] = val

        return validated

    def execute(self, call: ToolCallRequest) -> ToolExecutionResult:
        try:
            spec = self.get(call.name)
            clean_args = self._validate_args(spec.parameters_schema, call.arguments)
            output = spec.handler(clean_args)
            return ToolExecutionResult(call_id=call.call_id, name=call.name, ok=True, output=output)
        except ToolExecutionError as exc:
            return ToolExecutionResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                output={},
                error=str(exc),
            )


# --- Sample Read-Only Catalog / Inventory Tools ---
_SAMPLE_INVENTORY: dict[str, dict[str, Any]] = {
    "SKU-ELEC-101": {"name": "65W GaN USB-C Charger", "category": "electronics", "stock": 24, "unit_price": 28.5},
    "SKU-FOOD-204": {"name": "Jasmine Rice 5kg", "category": "food", "stock": 60, "unit_price": 14.0},
    "SKU-FASH-309": {"name": "Lightweight Running Sneakers", "category": "fashion", "stock": 0, "unit_price": 65.0},
}


def lookup_sku_stock(args: dict[str, Any]) -> dict[str, Any]:
    sku = args["sku"].strip().upper()
    item = _SAMPLE_INVENTORY.get(sku)
    if not item:
        return {"found": False, "sku": sku}
    return {"found": True, "sku": sku, **item}


def estimate_order_subtotal(args: dict[str, Any]) -> dict[str, Any]:
    sku = args["sku"].strip().upper()
    quantity = args["quantity"]
    item = _SAMPLE_INVENTORY.get(sku)
    if not item:
        return {"found": False, "sku": sku, "subtotal": 0.0}
    return {
        "found": True,
        "sku": sku,
        "quantity": quantity,
        "unit_price": item["unit_price"],
        "subtotal": round(float(item["unit_price"]) * quantity, 2),
        "in_stock": item["stock"] >= quantity,
    }


def build_default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="lookup_sku_stock",
            description="Looks up product name, category, stock count, and unit price by SKU.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "Product SKU identifier."},
                },
                "required": ["sku"],
                "additionalProperties": False,
            },
            handler=lookup_sku_stock,
        )
    )
    reg.register(
        ToolSpec(
            name="estimate_order_subtotal",
            description="Calculates order subtotal and checks stock availability for a SKU and quantity.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 1000},
                },
                "required": ["sku", "quantity"],
                "additionalProperties": False,
            },
            handler=estimate_order_subtotal,
        )
    )
    return reg


def parse_tool_calls_from_text(raw_text: str) -> list[ToolCallRequest]:
    """Parses optional {"tool_calls": [{"id": ..., "name": ..., "arguments": {...}}]} JSON."""
    try:
        obj = extract_json_object(raw_text)
    except StructuredOutputError:
        return []

    raw_calls = obj.get("tool_calls")
    if not isinstance(raw_calls, list):
        return []

    parsed_calls: list[ToolCallRequest] = []
    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            continue
        call_id = str(item.get("id") or f"call_{idx + 1}")
        args = item.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        parsed_calls.append(ToolCallRequest(call_id=call_id, name=name, arguments=args))
    return parsed_calls


def _dry_run_model_step(
    conversation: list[ChatMessage],
    step_idx: int,
    executions: list[ToolExecutionResult],
) -> str:
    if step_idx == 0 and executions == []:
        last_user = next((m.content for m in reversed(conversation) if m.role == "user"), "")
        if "sku-elec-101" in last_user.lower() or "charger" in last_user.lower():
            return json.dumps({
                "tool_calls": [
                    {"id": "call_1", "name": "lookup_sku_stock", "arguments": {"sku": "SKU-ELEC-101"}},
                    {"id": "call_2", "name": "estimate_order_subtotal", "arguments": {"sku": "SKU-ELEC-101", "quantity": 2}},
                ]
            })
        return "No tool needed; please provide a product SKU to check stock or pricing."

    summaries = [f"{ex.name} -> {ex.output}" for ex in executions if ex.ok]
    return "Verified from tools: " + "; ".join(summaries)


def run_tool_loop(
    client: LLMAPIClient,
    registry: ToolRegistry,
    user_prompt: str,
    max_steps: int = 4,
) -> ToolLoopSummary:
    """Runs a bounded model-to-tool execution loop and returns final response and audit log."""
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1.")

    tool_names = [t["function"]["name"] for t in registry.openai_tools()]
    system_msg = ChatMessage(
        role="system",
        content=(
            "You are an operations assistant. Use registered tools when factual SKU stock or pricing is required. "
            f"Available tools: {tool_names}. "
            'To call tools, output JSON: {"tool_calls": [{"id": "call_1", "name": "...", "arguments": {...}}]}. '
            "Once tool outputs are provided, give a concise final answer."
        ),
    )
    conversation: list[ChatMessage] = [
        system_msg,
        ChatMessage(role="user", content=user_prompt),
    ]

    all_executions: list[ToolExecutionResult] = []
    responses: list[LLMResponse] = []
    mode = "dry_run"

    for step in range(max_steps):
        resp = client.chat(messages=conversation, temperature=0.0)
        responses.append(resp)
        mode = resp.mode

        raw_assistant_text = (
            _dry_run_model_step(conversation, step, all_executions)
            if resp.mode == "dry_run"
            else resp.text
        )

        calls = parse_tool_calls_from_text(raw_assistant_text)
        conversation.append(ChatMessage(role="assistant", content=raw_assistant_text))

        if not calls:
            return ToolLoopSummary(
                final_text=raw_assistant_text,
                steps_used=step + 1,
                tool_executions=all_executions,
                responses=responses,
                mode=mode,
            )

        step_execs: list[ToolExecutionResult] = []
        for call in calls:
            exec_res = registry.execute(call)
            step_execs.append(exec_res)
            all_executions.append(exec_res)
            conversation.append(
                ChatMessage(
                    role="user",
                    content=f"[tool_result call_id={exec_res.call_id} name={exec_res.name}] {exec_res.to_tool_message_content()}",
                )
            )

    return ToolLoopSummary(
        final_text="Stopped after reaching maximum tool execution steps.",
        steps_used=max_steps,
        tool_executions=all_executions,
        responses=responses,
        mode=mode,
    )


if __name__ == "__main__":
    cfg = LLMConfig.from_env()
    client = LLMAPIClient(cfg, allow_dry_run=True)
    registry = build_default_registry()

    summary = run_tool_loop(
        client=client,
        registry=registry,
        user_prompt="Check stock and subtotal for 2 units of SKU-ELEC-101.",
        max_steps=4,
    )

    print("--- Day 117: Tool / Function Calling ---")
    print(f"Mode:        {summary.mode} | Steps used: {summary.steps_used}")
    print(f"Tool calls:  {len(summary.tool_executions)}")
    for ex in summary.tool_executions:
        print(f"  - {ex.name} (ok={ex.ok}): {ex.output or ex.error}")
    print(f"Final text:  {summary.final_text}")