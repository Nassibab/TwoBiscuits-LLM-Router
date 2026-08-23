"""Cache-aware cost model.

No ``usage`` field ships, so every token count here is an ESTIMATE and is
labelled as one. Two things matter and both are easy to get wrong:

1. In an agent loop the input grows monotonically and the per-call delta is
   small, so the cached share of input climbs past 90%. Pricing input as
   uncached massively overstates the cost of staying on the expensive model,
   which massively overstates a router's savings.

2. A model switch resets the prefix cache. That makes cost path-dependent:
   the price of call i depends on the model of call i-1. Hence the pairwise
   transition term that ``router.py`` feeds to the DP.

Break-even (shared prefix L dominant, 90% cached read, 1.25x write premium,
r = p_cheap / p_frontier):

    downgrade then return to frontier :  k > 11.5 * (1 + r) / (1 - r)
    downgrade and never return        : k > 11.5 * r / (1 - r)

At r = 0.1 that is ~15 consecutive cheap calls versus ~2. Optimal routes are
therefore block-structured and mostly monotone; a chattery interleaved route
means the cost model has a bug in it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# tokenisation
# ---------------------------------------------------------------------------

try:  # pragma: no cover - optional dependency
    import tiktoken

    _ENC = tiktoken.get_encoding("o200k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text, disallowed_special=()))

except Exception:  # pragma: no cover
    def count_tokens(text: str) -> int:
        """Fallback ESTIMATE: ~4 characters per token."""
        return max(1, len(text) // 4)


# ONE tokenizer is used for every model family. Families really do tokenize
# differently; sweep +-15% on the total and report the band.
TOKENIZER_SENSITIVITY = 0.15


def item_tokens(item: Any) -> int:
    """ESTIMATE of the tokens one input item occupies."""
    if not isinstance(item, dict):
        return count_tokens(str(item))
    # reasoning items may be redacted stubs; byte length of the opaque blob is
    # the only handle we have. Check empirically before trusting it.
    return count_tokens(json.dumps(item, ensure_ascii=False, separators=(",", ":")))


def tools_tokens(tools: Sequence[Any]) -> int:
    return sum(item_tokens(t) for t in tools)


# ---------------------------------------------------------------------------
# prices
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens. ASSUMED - publish the table and sweep it."""

    inp: float
    out: float
    cached_read_mult: float = 0.10   # Anthropic-style 90% discount
    cache_write_mult: float = 1.25

    @property
    def cached_read(self) -> float:
        return self.inp * self.cached_read_mult

    @property
    def cache_write(self) -> float:
        return self.inp * self.cache_write_mult


# OFFICIAL rates shipped with the starter kit (scripts/cost_model.py), per 1M
# tokens. Read the ordering off THIS, never off the model names: claude-fable-5
# is the PREMIUM tier at $10, and gpt-5.6-luna the cheapest at $0.20. A router
# built on name intuition ships inverted.
#
# Cached read is exactly 10% of uncached for every model. The starter does NOT
# model a cache-write premium, so the default write multiplier here is 1.0 -
# which makes the break-even prefactor (w-c)/c = 9.0, not the 11.5 you get under
# Anthropic's published 1.25x write premium. Set cache_write_mult=1.25 to see
# the frontier under the stricter regime and report both.
_P = {
    "claude-opus-5":     (5.00, 25.00),
    "claude-opus-4-8":   (5.00, 25.00),
    "claude-opus-4-6":   (5.00, 25.00),
    "claude-sonnet-5":   (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-fable-5":   (10.00, 50.00),   # premium tier - most expensive
    "gpt-5.6-sol":       (5.00, 30.00),
    "gpt-5.6-terra":     (2.00, 12.00),
    "gpt-5.6-luna":      (0.20,  1.20),   # cheapest
}
PRICES: dict[str, Price] = {
    m: Price(inp=i, out=o, cached_read_mult=0.10, cache_write_mult=1.00)
    for m, (i, o) in _P.items()
}

# family fallbacks by longest prefix, for ids not in the table
_FAMILY = {"claude-opus": (5.00, 25.00), "claude-sonnet": (2.00, 10.00),
           "claude-fable": (10.00, 50.00), "gpt-5.6": (2.00, 12.00)}

DEFAULT_PRICE = Price(inp=2.0, out=10.0, cached_read_mult=0.10,
                      cache_write_mult=1.00)


def price_of(model: str) -> Price:
    if model in PRICES:
        return PRICES[model]
    for fam in sorted(_FAMILY, key=len, reverse=True):
        if model.startswith(fam):
            i, o = _FAMILY[fam]
            return Price(inp=i, out=o, cached_read_mult=0.10, cache_write_mult=1.00)
    return DEFAULT_PRICE


# ---------------------------------------------------------------------------
# per-call token accounting
# ---------------------------------------------------------------------------


@dataclass
class CallTokens:
    """ESTIMATED token counts for one call, independent of which model runs it."""

    total_input: int
    shared_with_prev: int      # longest common item prefix with the previous call
    new_input: int
    output: int

    @classmethod
    def from_calls(cls, call, prev=None, out_items=None) -> "CallTokens":
        per_item = [item_tokens(i) for i in call.input]
        total = sum(per_item) + tools_tokens(call.tools)

        shared = 0
        if prev is not None:
            k = 0
            n = min(len(prev.input), len(call.input))
            while k < n and prev.phashes[k + 1] == call.phashes[k + 1]:
                k += 1
            shared = sum(per_item[:k]) + tools_tokens(call.tools)

        out_tok = sum(item_tokens(i) for i in (out_items or []))
        return cls(total, shared, total - shared, out_tok)


# ---------------------------------------------------------------------------
# pricing a call, given the previous model
# ---------------------------------------------------------------------------

RESET_ON_SWITCH = "reset"     # regime A - the challenge's stated model
PER_MODEL_CACHE = "per-model"  # regime B - content-keyed caches persist within TTL


def call_cost(
    tok: CallTokens,
    model: str,
    prev_model: str | None,
    *,
    regime: str = RESET_ON_SWITCH,
    seen_models: frozenset[str] = frozenset(),
    naive: bool = False,
) -> float:
    """USD for one call. ``seen_models`` is only used in regime B.

    ``naive=True`` prices all input as uncached - the mistake most submissions
    ship. Report naive and cache-aware on the same axis; the gap is the size
    of the error.
    """
    p = price_of(model)
    if naive:
        return (tok.total_input * p.inp + tok.output * p.out) / 1e6

    if regime == PER_MODEL_CACHE:
        warm = model in seen_models
    else:
        warm = prev_model == model

    if warm:
        inp = tok.shared_with_prev * p.cached_read + tok.new_input * p.inp
    else:
        # cold: whole prefix re-read AND written into this model's cache
        inp = tok.total_input * p.cache_write
    return (inp + tok.output * p.out) / 1e6


def route_cost(
    toks: Sequence[CallTokens],
    route: Sequence[str],
    *,
    regime: str = RESET_ON_SWITCH,
    naive: bool = False,
) -> float:
    total = 0.0
    prev: str | None = None
    seen: set[str] = set()
    for t, m in zip(toks, route):
        total += call_cost(t, m, prev, regime=regime, seen_models=frozenset(seen), naive=naive)
        seen.add(m)
        prev = m
    return total


# ---------------------------------------------------------------------------
# the closed-form result worth putting on a slide
# ---------------------------------------------------------------------------


def breakeven_run_length(r: float, *, cached_mult: float = 0.10,
                         write_mult: float = 1.00, returns: bool = True) -> float:
    """Consecutive cheap calls needed before a downgrade pays for itself.

    ``r`` is the cheap/frontier input price ratio. ``returns=True`` charges the
    frontier model's cache rebuild on the way back up - that term is what makes
    round-trip downgrades so expensive under a deep cache discount.
    """
    if not 0.0 < r < 1.0:
        raise ValueError("r must be in (0, 1)")
    extra = (write_mult - cached_mult) / cached_mult   # 11.5 at Anthropic rates
    num = (1.0 + r) if returns else r
    return extra * num / (1.0 - r)


if __name__ == "__main__":
    print(f"{'r':>6} {'return':>8} {'one-way':>8}")
    for r in (0.05, 0.1, 0.2, 0.33, 0.5):
        print(f"{r:>6} {breakeven_run_length(r):>8.1f} "
              f"{breakeven_run_length(r, returns=False):>8.1f}")
