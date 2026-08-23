"""The outcome ladder.

Nothing in the export says whether a task went well, so the label is
constructed - and the brief is explicit that a good metric is itself a result.
Build rungs, not a single proxy, and show that the rungs agree.

  rung 1  process signals, free, computable in minutes
  rung 2  rework from the next human turn - the closest thing here to a reward
  rung 3  pairwise judging on matched states, costed, biased, use last

A proxy is only credible if it independently recovers the tier order derived
from behaviour. If the frontier model scores *worse*, you have either a bad
proxy or difficulty-confounded assignment - and a per-task-cluster stratified
check is what tells those two apart.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

ERROR_PAT = re.compile(
    r"\b(error|exception|traceback|failed|failure|not found|denied|timeout|"
    r"invalid|unauthorized|refus|cannot|no such)\b",
    re.I,
)


# ---------------------------------------------------------------------------
# rung 1 - process signals from the trace
# ---------------------------------------------------------------------------


@dataclass
class ProcessSignals:
    n_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    hallucinated_tools: int = 0
    bad_arguments: int = 0
    repeated_calls: int = 0          # identical (name, args) issued twice
    terminated_with_message: bool = False
    extras: dict = field(default_factory=dict)

    @property
    def error_rate(self) -> float:
        return self.tool_errors / self.tool_calls if self.tool_calls else 0.0

    def score(self, w: dict[str, float] | None = None) -> float:
        """Composite in [0, 1], higher is better. Weights are STATED, and the
        frontier must survive a sweep over them - see ope.sensitivity_weights."""
        w = w or {"error": 0.35, "halluc": 0.2, "args": 0.15, "thrash": 0.1, "term": 0.2}
        n = max(1, self.n_calls)
        pen = (
            w["error"] * self.error_rate
            + w["halluc"] * min(1.0, self.hallucinated_tools / n)
            + w["args"] * min(1.0, self.bad_arguments / n)
            + w["thrash"] * min(1.0, self.repeated_calls / n)
            + w["term"] * (0.0 if self.terminated_with_message else 1.0)
        )
        return max(0.0, 1.0 - pen)


def process_signals(calls, traj) -> ProcessSignals:
    """Rung 1 over one reconstructed trajectory."""
    sig = ProcessSignals(n_calls=len(traj.call_idxs))
    seen: Counter[tuple[str, str]] = Counter()

    for ci in traj.call_idxs:
        c = calls[ci]
        declared = {t.get("name") for t in c.tools if isinstance(t, dict)}
        emitted = c.output_items(calls)
        if emitted is None:                       # terminal call
            continue
        for it in emitted:
            if it.get("type") != "function_call":
                continue
            sig.tool_calls += 1
            name = it.get("name", "")
            if name not in declared:
                sig.hallucinated_tools += 1
            raw = it.get("arguments", "")
            try:
                json.loads(raw) if isinstance(raw, str) else raw
            except (json.JSONDecodeError, TypeError):
                sig.bad_arguments += 1
            key = (name, raw if isinstance(raw, str) else json.dumps(raw, sort_keys=True))
            seen[key] += 1
            if seen[key] > 1:
                sig.repeated_calls += 1

        for it in c.env_items(calls):
            out = it.get("output", "")
            if isinstance(out, str) and ERROR_PAT.search(out[:2000]):
                sig.tool_errors += 1

    last = calls[traj.call_idxs[-1]]
    # the terminal call's own output is missing; a trajectory that ends on a
    # call whose parent already emitted a message is a different creature from
    # one that ran out of steps. Distinguish before either becomes a label.
    sig.terminated_with_message = last.last_item_type in {"message", "user", "assistant"}
    return sig


# ---------------------------------------------------------------------------
# state features - shared by the router and the matcher
# ---------------------------------------------------------------------------


def state_signature(calls, ci: int) -> tuple:
    """Coarse key for grouping comparable call states.

    Deliberately built ONLY from the prefix, never from the outcome: the router
    has to compute this at decision time, and the matcher must not condition on
    anything the treatment caused downstream.
    """
    c = calls[ci]
    last_tool = None
    last_err = False
    for it in reversed(c.input):
        if not isinstance(it, dict):
            continue
        if it.get("type") == "function_call_output":
            out = it.get("output", "")
            last_err = isinstance(out, str) and bool(ERROR_PAT.search(out[:2000]))
        if it.get("type") == "function_call":
            last_tool = it.get("name")
            break
    depth_bucket = min(c.position // 3, 6)
    return (last_tool, last_err, depth_bucket, len(c.tools))


def action_entropy(calls, sig_to_actions: dict[tuple, Counter]) -> dict[tuple, float]:
    """Empirical entropy of the NEXT action per state signature.

    Low-entropy states are ones where the corpus almost always does the same
    thing next: capability is not the binding constraint there. This is the
    router's best free feature and it doubles as the estimability filter -
    the same property that makes a call cheap to serve makes a swap cheap to
    estimate.
    """
    import math

    out = {}
    for sig, ctr in sig_to_actions.items():
        n = sum(ctr.values())
        if n == 0:
            out[sig] = 0.0
            continue
        h = -sum((v / n) * math.log2(v / n) for v in ctr.values() if v)
        out[sig] = h
    return out


def collect_next_actions(calls) -> dict[tuple, Counter]:
    table: dict[tuple, Counter] = {}
    for c in calls:
        emitted = c.output_items(calls)
        if emitted is None:
            continue
        act = "message"
        for it in emitted:
            if it.get("type") == "function_call":
                act = f"call:{it.get('name')}"
                break
        table.setdefault(state_signature(calls, c.idx), Counter())[act] += 1
    return table


def copy_rate(calls, ci: int, n: int = 8) -> float:
    """n-gram overlap between a call's recovered output and its input.

    High copy rate = the model was transcribing arguments already in context;
    cheap models do that fine. NOTE this is measured on the outcome, so the
    router must PREDICT it from the prefix rather than observe it.
    """
    c = calls[ci]
    emitted = c.output_items(calls)
    if not emitted:
        return 0.0
    out_txt = " ".join(json.dumps(i, ensure_ascii=False) for i in emitted).split()
    in_txt = " ".join(json.dumps(i, ensure_ascii=False) for i in c.input).split()
    if len(out_txt) < n:
        return 0.0
    grams = {tuple(in_txt[i:i + n]) for i in range(max(0, len(in_txt) - n + 1))}
    hits = sum(1 for i in range(len(out_txt) - n + 1) if tuple(out_txt[i:i + n]) in grams)
    return hits / max(1, len(out_txt) - n + 1)


# ---------------------------------------------------------------------------
# rung 2 - rework from the next human turn (stub: needs the real data shape)
# ---------------------------------------------------------------------------

REWORK_PAT = re.compile(
    r"\b(no,|not what|that's wrong|incorrect|try again|i meant|actually,|redo|"
    r"you missed|didn'?t work|still)\b",
    re.I,
)


def rework_signal(calls, traj, thread_index: dict[str, list[int]]) -> bool | None:
    """True if a later trajectory in the same thread opens with a correction.

    ``thread_index`` maps a thread key (recovered from shared prefix content -
    channel id, participant ids, whatever the system prompt exposes) to
    trajectory ids in order. Returns None when continuity cannot be recovered,
    which must be reported as missing rather than imputed as success.
    """
    raise NotImplementedError(
        "wire this once the real system-prompt / thread fields are visible; "
        "see AGENTS.md - this rung is worth more than any judge score"
    )


def first_user_text(calls, traj) -> str:
    c = calls[traj.call_idxs[0]]
    for it in c.input:
        if isinstance(it, dict) and it.get("role") == "user":
            content = it.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )
    return ""
