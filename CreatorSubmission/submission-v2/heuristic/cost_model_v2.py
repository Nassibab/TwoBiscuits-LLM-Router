#!/usr/bin/env python3
"""Provider-aware cache cost model on ESTIMATED input tokens.

This is the v2 replacement for ``cost_model.py``.  It keeps the old public
``trajectory_cost(calls, route) -> (usd, uncached_tokens)`` API so existing
routers can import it, while ``trajectory_cost_detail`` exposes the full
cache accounting.

What is observable in the Viktor export:
  * model id, input items, and tool definitions
  * exact item-level prefix equality

What is not observable:
  * actual tokens, cache usage fields, timestamps/TTL, output tokens, and the
    provider's rendered prompt

Consequently every token and dollar value produced here is an estimate.  The
default ``adjacent`` cache assumption is conservative: a switch is a miss and
an older model's cache is not assumed to survive a switch-back.  Calls are
assumed to occur within the provider TTL; use ``cache_mode='none'`` for the
opposite sensitivity bound.
"""

from dataclasses import asdict, dataclass
import json
import sys

from cost_model import DEFAULT_PRICING, load_pricing, price_of
from load_trajectories import est_tokens


@dataclass(frozen=True)
class CachePolicy:
    """Simplified current provider policy used for offline repricing."""

    minimum_prefix_tokens: int
    read_multiplier: float = 0.10
    write_multiplier: float = 1.25
    ttl_label: str = "unknown"


# Current-policy approximations. The export does not contain cache settings,
# so these represent the normal short-TTL / automatic-cache case.
CLAUDE_MINIMUMS = {
    "claude-opus-5": 512,
    "claude-fable-5": 512,
    "claude-opus-4-8": 1024,
    "claude-sonnet-5": 1024,
    "claude-sonnet-4-6": 1024,
    "claude-opus-4-6": 4096,
}


def cache_policy(model):
    """Return the cache policy approximation for a model id."""
    if model.startswith("gpt-5.6"):
        return CachePolicy(1024, ttl_label="30m")
    if model.startswith("claude"):
        return CachePolicy(
            CLAUDE_MINIMUMS.get(model, 1024),
            ttl_label="5m",
        )
    return CachePolicy(1024)


def estimated_prompt_tokens(request):
    """Estimated rendered prompt size, including stable tool definitions."""
    return est_tokens(request.get("tools", [])) + est_tokens(request.get("input", []))


def shared_prefix_tokens(prev_request, request, require_full_previous=True):
    """Estimate the exact shared rendered prefix, including tools.

    Providers render tools before messages. A tool definition or ordering
    change therefore invalidates the whole reusable prefix. Input items are
    counted only until the first unequal item.
    """
    prev_tools = prev_request.get("tools", [])
    tools = request.get("tools", [])
    if prev_tools != tools:
        return 0

    previous_input = prev_request.get("input", [])
    current_input = request.get("input", [])
    if require_full_previous and previous_input != current_input[:len(previous_input)]:
        # A partial common prefix does not prove that an eligible breakpoint
        # was written there. Repeated content alone is not a cache hit.
        return 0

    shared = est_tokens(tools)
    for previous_item, item in zip(previous_input, current_input):
        if previous_item != item:
            break
        shared += est_tokens(item)
    return min(shared, estimated_prompt_tokens(request))


@dataclass
class CostBreakdown:
    estimated_cost_usd: float = 0.0
    estimated_input_tokens: int = 0
    estimated_cache_read_tokens: int = 0
    estimated_cache_write_tokens: int = 0
    estimated_regular_input_tokens: int = 0
    estimated_no_cache_cost_usd: float = 0.0
    cache_hit_calls: int = 0
    cache_miss_calls: int = 0
    model_switches: int = 0

    @property
    def estimated_uncached_tokens(self):
        return self.estimated_cache_write_tokens + self.estimated_regular_input_tokens

    @property
    def cache_read_share(self):
        if not self.estimated_input_tokens:
            return 0.0
        return self.estimated_cache_read_tokens / self.estimated_input_tokens

    @property
    def savings_vs_no_cache_usd(self):
        return self.estimated_no_cache_cost_usd - self.estimated_cost_usd

    def to_dict(self):
        result = asdict(self)
        result.update({
            "estimated_uncached_tokens": self.estimated_uncached_tokens,
            "estimated_cache_read_share": self.cache_read_share,
            "estimated_savings_vs_no_cache_usd": self.savings_vs_no_cache_usd,
        })
        return result

    def add(self, other):
        """Accumulate another breakdown in place and return ``self``."""
        self.estimated_cost_usd += other.estimated_cost_usd
        self.estimated_input_tokens += other.estimated_input_tokens
        self.estimated_cache_read_tokens += other.estimated_cache_read_tokens
        self.estimated_cache_write_tokens += other.estimated_cache_write_tokens
        self.estimated_regular_input_tokens += other.estimated_regular_input_tokens
        self.estimated_no_cache_cost_usd += other.estimated_no_cache_cost_usd
        self.cache_hit_calls += other.cache_hit_calls
        self.cache_miss_calls += other.cache_miss_calls
        self.model_switches += other.model_switches
        return self


def marginal_call_cost_detail(
    request,
    model,
    previous_request=None,
    previous_model=None,
    pricing=None,
    cache_mode="adjacent",
):
    """Price one call given the immediately preceding request/model.

    This is the decision-time API for a sequential router. A different model
    is a complete target-cache miss; an exact, cache-eligible same-model prefix
    is a read. Only the part not read is written at the short-TTL write rate.
    """
    if cache_mode not in {"adjacent", "none"}:
        raise ValueError("cache_mode must be 'adjacent' or 'none'")

    pricing = pricing or load_pricing()
    result = CostBreakdown()
    total = estimated_prompt_tokens(request)
    uncached_price, cached_price, _ = price_of(model, pricing)
    result.estimated_input_tokens = total
    result.estimated_no_cache_cost_usd = total * uncached_price / 1_000_000

    switched = previous_request is not None and model != previous_model
    result.model_switches = int(switched)
    policy = cache_policy(model)
    cached = 0
    if (
        cache_mode == "adjacent"
        and previous_request is not None
        and not switched
    ):
        candidate = shared_prefix_tokens(previous_request, request)
        if candidate >= policy.minimum_prefix_tokens:
            cached = min(candidate, total)

    remaining = total - cached
    if cache_mode == "none":
        regular = total
        written = 0
    elif total >= policy.minimum_prefix_tokens:
        regular = 0
        written = remaining
    else:
        regular = remaining
        written = 0

    result.cache_hit_calls = int(cached > 0)
    result.cache_miss_calls = int(cached == 0)
    result.estimated_cache_read_tokens = cached
    result.estimated_cache_write_tokens = written
    result.estimated_regular_input_tokens = regular
    result.estimated_cost_usd = (
        cached * cached_price
        + written * uncached_price * policy.write_multiplier
        + regular * uncached_price
    ) / 1_000_000
    return result


def trajectory_cost_detail(calls, route, pricing=None, cache_mode="adjacent"):
    """Price an ordered sequence of requests under ``route``.

    ``cache_mode``:
      * ``adjacent`` (default): exact prefix reads only on consecutive calls
        served by the same model. A switch is a complete miss.
      * ``none``: sensitivity bound with no cache reads or writes; all input is
        charged at the ordinary uncached-input rate.

    For the provider-aware case, an eligible miss/new suffix is charged as a
    short-TTL cache write (1.25x). An eligible exact prefix hit is charged at
    the cached-input price from the challenge price sheet. This models a
    moving automatic/implicit breakpoint. Output cost is excluded.
    """
    calls = list(calls)
    route = list(route)
    if len(calls) != len(route):
        raise ValueError("calls and route must have the same length")
    if cache_mode not in {"adjacent", "none"}:
        raise ValueError("cache_mode must be 'adjacent' or 'none'")

    pricing = pricing or load_pricing()
    result = CostBreakdown()
    for index, (request, model) in enumerate(zip(calls, route)):
        result.add(marginal_call_cost_detail(
            request=request,
            model=model,
            previous_request=calls[index - 1] if index else None,
            previous_model=route[index - 1] if index else None,
            pricing=pricing,
            cache_mode=cache_mode,
        ))

    return result


def trajectory_cost(calls, route, pricing=None, cache_mode="adjacent"):
    """Backward-compatible cost API used by baseline/heuristic routers."""
    detail = trajectory_cost_detail(calls, route, pricing, cache_mode)
    return detail.estimated_cost_usd, detail.estimated_uncached_tokens


def logged_route(calls):
    return [call["model"] for call in calls]


def _is_assistant_output(item):
    """Whether an input item was produced by an earlier model response."""
    if not isinstance(item, dict):
        return False
    item_type = item.get("type")
    if item_type in {
        "reasoning",
        "function_call",
        "custom_tool_call",
    }:
        return True
    return item_type == "message" and item.get("role") == "assistant"


def recover_prefix_calls(request, include_current=True):
    """Recover model-request prefixes embedded in one exported request.

    An exported row contains the full prior interaction. Each contiguous batch
    of assistant-produced items is the output of an earlier model request, so
    the items before that batch approximate that request's input. Parallel tool
    calls in one assistant response remain one model request.

    The returned synthetic requests all retain the original model and tools.
    ``include_current`` includes the exported request itself, whose output is
    the only response not present in its input history.
    """
    items = request.get("input", [])
    starts = []
    previous_was_assistant = False
    for index, item in enumerate(items):
        is_assistant = _is_assistant_output(item)
        if is_assistant and not previous_was_assistant:
            starts.append(index)
        previous_was_assistant = is_assistant

    prefix_lengths = starts + ([len(items)] if include_current else [])
    # Avoid duplicate empty/current snapshots in unusual rows.
    prefix_lengths = list(dict.fromkeys(prefix_lengths))
    return [
        {
            "model": request["model"],
            "tools": request.get("tools", []),
            "input": items[:prefix_length],
        }
        for prefix_length in prefix_lengths
    ]


def whole_request_route_cost_detail(
    request, model=None, pricing=None, cache_mode="adjacent"
):
    """Price the recoverable full trajectory prefix contained in one row.

    This is preferable to cross-row grouping when evaluating a policy that
    assigns one model to the entire job. It may still overcount if the export
    contains multiple sampled prefixes from the same real trajectory; the
    dataset has no trajectory id with which to remove that ambiguity.
    """
    calls = recover_prefix_calls(request)
    selected_model = model or request["model"]
    return trajectory_cost_detail(
        calls, [selected_model] * len(calls), pricing, cache_mode
    )


def compare_whole_request_routes(
    request, routed_model, pricing=None, cache_mode="adjacent"
):
    """Compare logged and candidate whole-job models on one exported row."""
    calls = recover_prefix_calls(request)
    logged = [request["model"]] * len(calls)
    routed = [routed_model] * len(calls)
    return compare_routes(calls, logged, routed, pricing, cache_mode)


def compare_routes(calls, logged, routed, pricing=None, cache_mode="adjacent"):
    """Return an explicit logged-vs-routed input-cost comparison."""
    logged_detail = trajectory_cost_detail(calls, logged, pricing, cache_mode)
    routed_detail = trajectory_cost_detail(calls, routed, pricing, cache_mode)
    delta = routed_detail.estimated_cost_usd - logged_detail.estimated_cost_usd
    saving = -delta
    saving_pct = (
        saving / logged_detail.estimated_cost_usd
        if logged_detail.estimated_cost_usd
        else 0.0
    )
    return {
        "logged": logged_detail.to_dict(),
        "routed": routed_detail.to_dict(),
        "estimated_cost_delta_usd": delta,
        "estimated_saving_usd": saving,
        "estimated_saving_fraction": saving_pct,
    }


def _self_test():
    tools = [{"type": "function", "name": "lookup", "description": "x" * 5000}]
    first = {"model": "claude-opus-5", "tools": tools, "input": [
        {"type": "message", "role": "user", "content": "start"},
    ]}
    second = {"model": "claude-opus-5", "tools": tools, "input": first["input"] + [
        {"type": "function_call", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "output": "ok"},
    ]}
    same = trajectory_cost_detail([first, second], ["claude-opus-5"] * 2)
    switched = trajectory_cost_detail(
        [first, second], ["claude-opus-5", "claude-sonnet-5"]
    )
    assert same.cache_hit_calls == 1 and same.cache_miss_calls == 1
    assert switched.cache_hit_calls == 0 and switched.cache_miss_calls == 2
    assert switched.model_switches == 1
    assert same.estimated_cache_read_tokens > 0
    embedded = {
        "model": "claude-opus-5",
        "tools": tools,
        "input": first["input"] + [
            {"type": "function_call", "name": "lookup", "arguments": "{}"},
            {"type": "function_call_output", "output": "ok"},
            {"type": "message", "role": "assistant", "content": "done"},
        ],
    }
    recovered = recover_prefix_calls(embedded)
    assert len(recovered) == 3
    assert recovered[0]["input"] == first["input"]
    assert recovered[-1]["input"] == embedded["input"]
    print("cost_model_v2 self-test: PASS")
    print(json.dumps({"same_model": same.to_dict(), "switched": switched.to_dict()}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        _self_test()
    else:
        print("Import this module from a router, or run: python scripts/cost_model_v2.py --self-test")
