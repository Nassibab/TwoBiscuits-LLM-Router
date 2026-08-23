"""Feature/label extraction over within-line steps.

The export's chunk 01 carries roughly one snapshot per task, so cross-line
prefix linking finds nothing (measured link rate 0.00). The trajectory lives
INSIDE each line: `input` is a prefix, and one model served all of it, so every
action in that prefix is attributable to the line's model.

    1,000 lines  ->  17,762 (state, action, model) observations

This module turns `recon.Step` objects into the three things everything
downstream needs: prefix-only features, per-step labels, and cache-aware token
counts. Cumulative token sums are computed once per line, so cost accounting is
O(items) rather than O(items^2).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from costing import CallTokens, item_tokens, tools_tokens
from labels import (IRREVERSIBLE_ROLES, ROLES, Outcome,  # noqa: F401
                    annotate_silent, role_of, step_outcome)

# Matches the shapes the real export actually uses: JSON envelopes with
# "success": false, plus prose errors. Verified against chunk 01 - a naive
# \berror\b alone over-fires on tool payloads that merely mention the word.
ERROR_PAT = re.compile(
    r'"(?:success|ok)"\s*:\s*false'
    r'|"error"\s*:\s*"(?!null)'
    r'|\b(?:traceback|exception|command not found|no such file|permission denied'
    r'|timed? ?out|rate.?limit|not found|failed to)\b',
    re.I,
)

# Tools whose invocation has effects outside the agent. Taken from the real
# toolset. A capability floor applies to steps likely to emit one of these.
IRREVERSIBLE_TOOLS = {
    "bash", "shell_command", "apply_patch", "file_edit", "file_write",
    "coworker_send_slack_message", "coworker_send_msteams_message",
    "send_message_to_thread", "submit_draft", "coworker_upload_to_slack",
    "coworker_upload_to_channel", "coworker_delete_channel_message",
}

FEATURE_ORDER = [
    "depth", "log_prefix_tokens", "after_error", "action_entropy",
    "n_tools", "n_prior_calls", "prior_error_rate", "reasoning_ratio",
    "cached_share", "irreversible_available",
]


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------


def outcome(step) -> Outcome:
    declared = {t.get("name") for t in step.tools if isinstance(t, dict)}
    return step_outcome(step, declared)


def label(step) -> int:
    return int(outcome(step).failed)


def action_class(step) -> str:
    """Family-neutral action class. Uses the tool ROLE, never the raw name -
    raw names identify the model family in this export."""
    a = step.action
    if not isinstance(a, dict):
        return "unknown"
    t = a.get("type")
    if t in ("function_call", "custom_tool_call"):
        return f"call:{role_of(a.get('name'))}"
    if t == "reasoning":
        return "reasoning"
    return "message"


# ---------------------------------------------------------------------------
# state abstraction
# ---------------------------------------------------------------------------


def signature(step, prior: dict) -> tuple:
    """Coarse state key, prefix-only, family-neutral."""
    return (prior.get("last_role", "none"), int(prior.get("last_error", 0)),
            min(prior.get("n_calls", 0) // 3, 6),
            min(prior.get("steps_since_error", 9), 3))


def scan_line(steps: Sequence) -> list[dict]:
    """Running prefix state for each step of one line, in order.

    Everything here is causally prior to the step it is attached to, so it is
    safe as a router feature. Nothing peeks at the current step's action.
    """
    out = []
    last_role, last_err, n_calls, n_err = "none", 0, 0, 0
    n_reason, n_timeout, n_empty, n_trunc = 0, 0, 0, 0
    since_err, streak, prev_out_tok, seen = 9, 0, 0, set()

    for k, s in enumerate(steps):
        out.append({
            "last_role": last_role,
            "last_error": last_err,
            "n_calls": n_calls,
            "prior_error_rate": (n_err / n_calls) if n_calls else 0.0,
            "reasoning_ratio": (n_reason / k) if k else 0.0,
            "steps_since_error": since_err,
            "prior_timeouts": n_timeout,
            "prior_empty": n_empty,
            "prior_truncated": n_trunc,
            "repeat_streak": streak,
            "prev_out_tokens": prev_out_tok,
            "distinct_roles": len(seen),
        })
        cls = action_class(s)
        prev_out_tok = item_tokens(s.action) if isinstance(s.action, dict) else 0
        if cls.startswith("call:"):
            role = cls[5:]
            streak = streak + 1 if role == last_role else 0
            last_role = role
            seen.add(role)
            n_calls += 1
            o = outcome(s)
            last_err = int(o.failed)
            n_err += last_err
            n_timeout += o.timeout
            n_empty += o.empty
            n_trunc += o.truncated
            since_err = 0 if last_err else min(since_err + 1, 9)
        elif cls == "reasoning":
            n_reason += 1
        else:
            last_err, since_err = 0, min(since_err + 1, 9)
    return out


def entropy_table(all_line_steps: Sequence[Sequence]) -> dict[tuple, float]:
    """Empirical entropy of the NEXT action class per state signature."""
    table: dict[tuple, Counter] = defaultdict(Counter)
    for line in all_line_steps:
        prior = scan_line(line)
        for s, p in zip(line, prior):
            table[signature(s, p)][action_class(s)] += 1
    out = {}
    for sig, ctr in table.items():
        n = sum(ctr.values())
        out[sig] = -sum((v / n) * math.log2(v / n) for v in ctr.values() if v) if n else 0.0
    return out


# ---------------------------------------------------------------------------
# tokens - one cumulative pass per line
# ---------------------------------------------------------------------------


def line_tokens(call, steps: Sequence) -> list[CallTokens]:
    """Step i's request is the prefix up to its own depth, so the shared prefix
    with step i-1 is EXACTLY step i-1's whole request - no LCP search needed."""
    per_item = [item_tokens(it) for it in call.input]
    cum = [0]
    for t in per_item:
        cum.append(cum[-1] + t)
    head = tools_tokens(call.tools)

    out, prev_total = [], 0
    for s in steps:
        total = cum[s.depth] + head
        out_tok = item_tokens(s.action) if isinstance(s.action, dict) else 0
        out.append(CallTokens(total_input=total, shared_with_prev=prev_total,
                              new_input=total - prev_total, output=out_tok))
        prev_total = total
    return out


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

NUMERIC = [
    "depth", "log_prefix_tokens", "after_error", "action_entropy",
    "n_tools", "n_prior_calls", "prior_error_rate", "reasoning_ratio",
    "cached_share", "steps_since_error", "prior_timeouts", "prior_empty",
    "prior_truncated", "repeat_streak", "log_prev_out_tokens",
    "distinct_roles", "irreversible_available",
]
ROLE_FEATURES = [f"last_role={r}" for r in ROLES]
FEATURE_ORDER = NUMERIC + ROLE_FEATURES


def features(step, prior: dict, tok: CallTokens, ent: dict) -> list[float]:
    """Prefix-only, family-neutral.

    `last_role` is one-hot encoded rather than passed as a raw tool name: raw
    names would let the model read off the family (bash vs shell_command) and
    so would smuggle the treatment into the feature vector.
    """
    roles = {role_of(t.get("name")) for t in step.tools if isinstance(t, dict)}
    lr = prior.get("last_role", "none")
    base = [
        float(step.depth),
        float(np.log1p(tok.total_input)),
        float(prior.get("last_error", 0)),
        float(ent.get(signature(step, prior), 0.0)),
        float(len(step.tools)),
        float(prior.get("n_calls", 0)),
        float(prior.get("prior_error_rate", 0.0)),
        float(prior.get("reasoning_ratio", 0.0)),
        float(tok.shared_with_prev / tok.total_input) if tok.total_input else 0.0,
        float(prior.get("steps_since_error", 9)),
        float(prior.get("prior_timeouts", 0)),
        float(prior.get("prior_empty", 0)),
        float(prior.get("prior_truncated", 0)),
        float(prior.get("repeat_streak", 0)),
        float(np.log1p(prior.get("prev_out_tokens", 0))),
        float(prior.get("distinct_roles", 0)),
        float(bool(roles & IRREVERSIBLE_ROLES)),
    ]
    return base + [1.0 if lr == r else 0.0 for r in ROLES]


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    sev: np.ndarray
    model: list
    groups: np.ndarray
    sigs: list
    toks: list
    steps: list
    outcomes: list
    is_call: np.ndarray = None   # failure is only POSSIBLE on tool-call steps
    y_env: np.ndarray = None     # environment-reported failures only
    silent: np.ndarray = None    # (n, 3) result_ignored / unnecessary / fabricated

    def __len__(self) -> int:
        return len(self.y)


def build(calls, unroll_fn):
    lines = [unroll_fn(c) for c in calls]
    ent = entropy_table(lines)

    X, y, sev, mo, groups, sigs, toks, keep, outs = [], [], [], [], [], [], [], [], []
    y_env, silent = [], []
    for c, line in zip(calls, lines):
        if not line:
            continue
        prior = scan_line(line)
        tk = line_tokens(c, line)
        flags = annotate_silent(line)
        for s, p, t, fl in zip(line, prior, tk, flags):
            o = outcome(s)
            y_env.append(int(o.failed))
            silent.append([fl["result_ignored"], fl["unnecessary"], fl["fabricated"]])
            # COMPOSITE label: the environment's verdict OR a silent failure.
            # ToolFailBench (arXiv:2607.04686) shows the silent modes dominate,
            # and here result-ignore alone (4.9%) exceeds env failures (3.7%).
            o.failed = int(o.failed or fl["result_ignored"] or fl["fabricated"])
            X.append(features(s, p, t, ent))
            y.append(int(o.failed))
            sev.append(o.severity)
            mo.append(s.model)
            groups.append(c.idx)
            sigs.append(signature(s, p))
            toks.append(t)
            keep.append(s)
            outs.append(o)
    is_call = np.array([action_class(s).startswith("call:") for s in keep])
    return Dataset(np.array(X, dtype=float), np.array(y, dtype=int),
                   np.array(sev, dtype=float), mo, np.array(groups),
                   sigs, toks, keep, outs, is_call,
                   np.array(y_env, dtype=int), np.array(silent, dtype=int)), ent
