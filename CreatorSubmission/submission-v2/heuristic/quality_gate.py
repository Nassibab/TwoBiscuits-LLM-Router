#!/usr/bin/env python3
"""Shared operational-quality metric and conservative pre-call gate.

The challenge export does not contain the current model response, authoritative
task completion, or counterfactual responses from other models.  The primary
observable outcome is therefore operational execution quality:

    Y_execution = 1 when no historical tool output reports a structured failure

Structured failure means a non-zero ``exit_code``, ``success: false``, a
non-empty ``error`` field, or a traceback.  This is a post-call label.  The
router gate below uses only information visible in the request prefix before
the current model call.
"""

from dataclasses import asdict, dataclass
import json
import re


TOOL_CALL_TYPES = ("function_call", "custom_tool_call")
TOOL_OUTPUT_TYPES = ("function_call_output", "custom_tool_call_output")
POLLING_MARKERS = ("wait", "poll")
EXIT_CODE_RE = re.compile(
    r"[\"']?exit_code[\"']?\s*[:=]\s*(-?\d+)", re.IGNORECASE
)
MIN_TARGET_SUPPORT = 50
MAX_REPEAT_STREAK = 4


@dataclass(frozen=True)
class FailureComponents:
    exit_nonzero: bool = False
    success_false: bool = False
    error_field: bool = False
    traceback: bool = False

    @property
    def failed(self):
        return any(asdict(self).values())

    def to_dict(self):
        result = asdict(self)
        result["failed"] = self.failed
        return result


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    reason: str
    current_family: str
    target_family: str
    target_support: int
    after_error: bool
    repeat_streak: int
    has_image: bool

    def to_dict(self):
        return asdict(self)


def as_text(value):
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _parse_json(value):
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return None
    return None


def failure_components(output):
    """Extract machine-reported failure fields from one tool output."""
    parsed = _parse_json(output)
    raw = as_text(output)
    state = {
        "exit_nonzero": False,
        "success_false": False,
        "error_field": False,
        "traceback": "traceback" in raw.lower(),
    }

    def visit(node):
        if isinstance(node, dict):
            for key, child in node.items():
                lowered = str(key).lower()
                if lowered == "exit_code":
                    try:
                        state["exit_nonzero"] |= int(child) != 0
                    except (TypeError, ValueError):
                        pass
                elif lowered == "success" and child is False:
                    state["success_false"] = True
                elif lowered == "error" and child not in (
                    None, "", False, [], {}
                ):
                    state["error_field"] = True
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    if parsed is not None:
        visit(parsed)
    else:
        state["exit_nonzero"] = any(
            int(match.group(1)) != 0 for match in EXIT_CODE_RE.finditer(raw)
        )

    return FailureComponents(**state)


def execution_metrics(request):
    """Return the declared post-call operational outcome for one logged row."""
    outputs = [
        item.get("output", "")
        for item in request.get("input", [])
        if item.get("type") in TOOL_OUTPUT_TYPES
    ]
    components = [failure_components(output) for output in outputs]
    failures = sum(component.failed for component in components)
    n_outputs = len(outputs)
    return {
        "n_tool_outputs": n_outputs,
        "n_structured_failures": failures,
        "Y_execution": int(failures == 0),
        "Q_execution": 1.0 - failures / max(1, n_outputs),
        "failure_components": {
            name: sum(getattr(component, name) for component in components)
            for name in (
                "exit_nonzero", "success_false", "error_field", "traceback"
            )
        },
        "exact_nonpolling_repeats": exact_nonpolling_repeats(request),
    }


def model_family(model):
    if model.startswith("claude-"):
        return "claude"
    if model.startswith("gpt-"):
        return "gpt"
    return model.split("-", 1)[0]


def is_polling_tool(name):
    lowered = (name or "").lower()
    return any(marker in lowered for marker in POLLING_MARKERS)


def call_payload(item):
    if item.get("type") == "custom_tool_call":
        return as_text(item.get("input", ""))
    return as_text(item.get("arguments", ""))


def _canonical_role(name):
    lowered = (name or "").lower()
    if is_polling_tool(lowered):
        return "wait"
    if lowered in ("bash", "shell_command"):
        return "shell"
    if lowered in ("apply_patch", "file_edit", "file_write"):
        return "patch"
    if lowered == "file_read":
        return "read"
    if "image" in lowered:
        return "image"
    if "send" in lowered or "post" in lowered:
        return "send"
    if "upload" in lowered or "download" in lowered:
        return "transfer"
    if "submit" in lowered:
        return "submit"
    if "delete" in lowered or "admin" in lowered:
        return "admin"
    if "browser" in lowered or "ui" in lowered:
        return "ui"
    return lowered or "other"


def exact_nonpolling_repeats(request):
    signatures = []
    for item in request.get("input", []):
        if item.get("type") not in TOOL_CALL_TYPES:
            continue
        if is_polling_tool(item.get("name", "")):
            continue
        signatures.append((item.get("name", ""), call_payload(item)[:200]))
    return len(signatures) - len(set(signatures))


def repeat_streak(request):
    """Consecutive same-role actions before the current call; polls do not gate."""
    roles = [
        _canonical_role(item.get("name", ""))
        for item in request.get("input", [])
        if item.get("type") in TOOL_CALL_TYPES
    ]
    if not roles or roles[-1] == "wait":
        return 0
    latest = roles[-1]
    streak = 0
    for role in reversed(roles):
        if role != latest:
            break
        streak += 1
    return streak


def latest_output_failed(request):
    for item in reversed(request.get("input", [])):
        if item.get("type") in TOOL_OUTPUT_TYPES:
            return failure_components(item.get("output", "")).failed
    return False


def has_image(request):
    for item in request.get("input", []):
        if "image" in str(item.get("type", "")).lower():
            return True
        content = item.get("content", [])
        if isinstance(content, list):
            for part in content:
                if (
                    isinstance(part, dict)
                    and "image" in str(part.get("type", "")).lower()
                ):
                    return True
    return False


def quality_gate(
    request,
    current_model,
    target_model,
    model_support,
    min_target_support=MIN_TARGET_SUPPORT,
    max_repeat_streak=MAX_REPEAT_STREAK,
):
    """Return a conservative, auditable pre-call downgrade decision."""
    current_family = model_family(current_model)
    target_family = model_family(target_model)
    support = int((model_support or {}).get(target_model, 0))
    after_error = latest_output_failed(request)
    streak = repeat_streak(request)
    image_present = has_image(request)

    common = {
        "current_family": current_family,
        "target_family": target_family,
        "target_support": support,
        "after_error": after_error,
        "repeat_streak": streak,
        "has_image": image_present,
    }
    if current_family != target_family:
        return GateDecision(False, "cross_family", **common)
    if image_present:
        return GateDecision(False, "image_parity_unvalidated", **common)
    if support < min_target_support:
        return GateDecision(False, "insufficient_target_support", **common)
    if after_error:
        return GateDecision(False, "recovery_lock", **common)
    if streak >= max_repeat_streak:
        return GateDecision(False, "repeat_streak", **common)
    return GateDecision(True, "quality_gate_passed", **common)
