"""Trajectory reconstruction from the Viktor export.

The export ships one JSONL line per LLM request with exactly three fields:
``model``, ``input``, ``tools``. No trajectory ids, no ``output``, no ``usage``.

``input`` is a monotonically growing transcript, so structure is recoverable:

* the parent of a call is the call whose ``input`` is the longest strict prefix
  of its own ``input``;
* a call's *output* is the delta into its child's input, split by item type
  (``message`` / ``function_call`` / ``reasoning`` = model, ``function_call_output``
  = environment);
* a trie node with more than one child is a fork - two calls that shared a
  prefix and then diverged. Cross-model forks are directly observed call-level
  counterfactuals; same-model forks are the replay noise floor.

Everything here is exact. No fuzzy matching, no heuristics.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

# Verified against trajectories_v1_01.jsonl: the export also uses
# custom_tool_call / custom_tool_call_output, and `message` is ambiguous -
# system, user AND assistant messages all carry type="message", so the model's
# own output must be identified by (type, role), not type alone. Splitting on
# type only mislabels mid-trajectory USER messages (473 of them in chunk 01)
# as model output.
MODEL_CALL_TYPES = {"function_call", "custom_tool_call", "reasoning"}
ENV_ITEM_TYPES = {"function_call_output", "custom_tool_call_output"}
MODEL_MESSAGE_ROLES = {"assistant"}
ENV_MESSAGE_ROLES = {"user", "system"}


def is_model_item(it) -> bool:
    if not isinstance(it, dict):
        return False
    t = it.get("type")
    if t in MODEL_CALL_TYPES:
        return True
    return t == "message" and it.get("role") in MODEL_MESSAGE_ROLES


def is_env_item(it) -> bool:
    if not isinstance(it, dict):
        return False
    t = it.get("type")
    if t in ENV_ITEM_TYPES:
        return True
    return t == "message" and it.get("role") in ENV_MESSAGE_ROLES


# kept for backwards compatibility with earlier code
MODEL_ITEM_TYPES = MODEL_CALL_TYPES

# ---------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------


def canon(item: Any) -> str:
    """Stable serialisation of one input item."""
    return json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def item_hash(item: Any) -> bytes:
    return hashlib.blake2b(canon(item).encode("utf-8"), digest_size=16).digest()


def prefix_hashes(items: list[Any]) -> list[bytes]:
    """Merkle chain: ``out[k]`` fingerprints ``items[:k]``.

    Length ``len(items) + 1``; ``out[0]`` is the empty prefix. Chaining means
    every prefix gets a fingerprint in one pass rather than O(n^2) re-hashing.
    """
    out = [b"\x00" * 16]
    acc = out[0]
    for it in items:
        acc = hashlib.blake2b(acc + item_hash(it), digest_size=16).digest()
        out.append(acc)
    return out


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------


@dataclass
class Call:
    idx: int                      # line index in the concatenated export
    model: str
    input: list[Any]
    tools: list[Any]
    phashes: list[bytes] = field(repr=False, default_factory=list)

    parent: int | None = None     # idx of parent call
    children: list[int] = field(default_factory=list)
    traj_id: int = -1
    position: int = -1            # 0-based position within its trajectory

    @property
    def n_items(self) -> int:
        return len(self.input)

    @property
    def full_hash(self) -> bytes:
        return self.phashes[-1]

    @property
    def last_item_type(self) -> str:
        if not self.input:
            return "empty"
        it = self.input[-1]
        return it.get("type", it.get("role", "unknown")) if isinstance(it, dict) else "unknown"

    def output_items(self, calls: list["Call"]) -> list[Any] | None:
        """Items this call emitted, recovered from its (first) child.

        ``None`` for terminal calls - their final output is the one thing the
        export genuinely does not contain.
        """
        if not self.children:
            return None
        child = calls[self.children[0]]
        delta = child.input[self.n_items:]
        return [d for d in delta if is_model_item(d)]

    def env_items(self, calls: list["Call"]) -> list[Any]:
        if not self.children:
            return []
        child = calls[self.children[0]]
        delta = child.input[self.n_items:]
        return [d for d in delta if is_env_item(d)]


@dataclass
class Trajectory:
    traj_id: int
    model: str
    call_idxs: list[int]          # root -> leaf, one branch
    forked: bool = False

    def __len__(self) -> int:
        return len(self.call_idxs)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def iter_lines(export_dir: str | Path) -> Iterator[dict]:
    for path in sorted(Path(export_dir).glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)


def load_calls(export_dir: str | Path) -> list[Call]:
    calls: list[Call] = []
    for i, rec in enumerate(iter_lines(export_dir)):
        items = rec.get("input") or []
        calls.append(
            Call(
                idx=i,
                model=rec.get("model", "<missing>"),
                input=items,
                tools=rec.get("tools") or [],
                phashes=prefix_hashes(items),
            )
        )
    return calls


# ---------------------------------------------------------------------------
# linking
# ---------------------------------------------------------------------------


def link(calls: list[Call]) -> None:
    """Attach parent/child edges by longest-strict-prefix matching. In place.

    O(total items). For each call we walk its prefix fingerprints from longest
    to shortest and stop at the first one that is some other call's full input.
    """
    by_full: dict[bytes, list[int]] = defaultdict(list)
    for c in calls:
        by_full[c.full_hash].append(c.idx)

    for c in calls:
        for k in range(c.n_items - 1, -1, -1):
            cands = by_full.get(c.phashes[k])
            if not cands:
                continue
            # exclude self and any call with the same length (a duplicate line)
            parent = next((j for j in cands if j != c.idx and calls[j].n_items == k), None)
            if parent is None:
                continue
            c.parent = parent
            calls[parent].children.append(c.idx)
            break


def build_trajectories(calls: list[Call]) -> list[Trajectory]:
    """One Trajectory per root-to-leaf branch.

    A forked node yields several trajectories sharing a prefix; each is marked
    ``forked=True`` so downstream code can decide whether to dedupe.
    """
    roots = [c.idx for c in calls if c.parent is None]
    trajs: list[Trajectory] = []

    for root in roots:
        stack: list[tuple[int, list[int]]] = [(root, [root])]
        while stack:
            node, path = stack.pop()
            kids = calls[node].children
            if not kids:
                tid = len(trajs)
                forked = any(len(calls[p].children) > 1 for p in path)
                trajs.append(Trajectory(tid, calls[root].model, list(path), forked))
                for pos, ci in enumerate(path):
                    calls[ci].traj_id = tid
                    calls[ci].position = pos
                continue
            for k in kids:
                stack.append((k, path + [k]))
    return trajs


def forks(calls: list[Call]) -> list[dict]:
    """Branch points, annotated with whether the children differ in model.

    Cross-model forks are the single most valuable object in the export: an
    observed call-level counterfactual. Report both counts on slide one.
    """
    out = []
    for c in calls:
        if len(c.children) < 2:
            continue
        models = sorted({calls[k].model for k in c.children})
        out.append(
            {
                "at": c.idx,
                "position": c.position,
                "n_children": len(c.children),
                "models": models,
                "cross_model": len(models) > 1,
            }
        )
    return out


def reconstruct(export_dir: str | Path) -> tuple[list[Call], list[Trajectory]]:
    calls = load_calls(export_dir)
    link(calls)
    trajs = build_trajectories(calls)
    return calls, trajs


# ---------------------------------------------------------------------------


def summary(calls: list[Call], trajs: list[Trajectory]) -> dict:
    fk = forks(calls)
    lengths = [len(t) for t in trajs]
    models: dict[str, int] = defaultdict(int)
    for t in trajs:
        models[t.model] += 1
    return {
        "calls": len(calls),
        "trajectories": len(trajs),
        "orphans": sum(1 for c in calls if c.parent is None),
        "terminal_calls": sum(1 for c in calls if not c.children),
        "len_min": min(lengths, default=0),
        "len_median": sorted(lengths)[len(lengths) // 2] if lengths else 0,
        "len_max": max(lengths, default=0),
        "forks": len(fk),
        "cross_model_forks": sum(1 for f in fk if f["cross_model"]),
        "model_mix": dict(sorted(models.items(), key=lambda kv: -kv[1])),
    }


if __name__ == "__main__":
    import sys

    d = sys.argv[1] if len(sys.argv) > 1 else "export"
    c, t = reconstruct(d)
    print(json.dumps(summary(c, t), indent=2))


# ---------------------------------------------------------------------------
# within-line unrolling  -  THE PRIMARY DATA PATH
# ---------------------------------------------------------------------------
#
# Measured on trajectories_v1_01.jsonl: cross-line prefix linking yields a link
# rate of 0.00, because that chunk carries roughly ONE snapshot per task (929 of
# 953 opening-message groups are singletons). Consecutive requests of the same
# task are largely absent.
#
# That does not cost you the trajectory - it relocates it. Each line's `input`
# IS a trajectory prefix, and because one model serves a whole trajectory, every
# action inside that prefix was produced by the line's model. So a single line
# with k tool calls yields k (state, action, model) observations rather than one.
# On chunk 01 that is 10,422 observations from 1,000 lines.
#
# Cross-line linking still runs and still matters when more chunks ship; it is
# now an enrichment step, not the foundation.


@dataclass
class Step:
    """One recovered decision point inside a logged line."""

    line_idx: int
    model: str
    depth: int                  # number of input items preceding this action
    prefix: list = field(repr=False, default_factory=list)
    action: dict | None = None  # the model's emission at this depth
    env: list = field(default_factory=list)   # environment response to it
    tools: list = field(repr=False, default_factory=list)

    @property
    def action_name(self) -> str | None:
        return self.action.get("name") if isinstance(self.action, dict) else None

    @property
    def is_terminal(self) -> bool:
        return self.action is not None and self.action.get("type") == "message"


def unroll(call: "Call") -> list[Step]:
    """Expand one logged line into its decision points.

    Walks the item list; every model item is an action taken at that depth, and
    the environment items that immediately follow are its response. The prefix
    is a view (slice) rather than a copy, so this stays cheap on 400-item lines.
    """
    steps: list[Step] = []
    items = call.input

    # Parallel tool calls are emitted as a batch followed by a batch of
    # outputs. Contiguous look-ahead assigns every output to the final call.
    # Pair by call_id first; use a one-item contiguous fallback only for old
    # rows/fixtures that genuinely omit IDs.
    outputs_by_id: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        if is_env_item(item) and item.get("type") in ENV_ITEM_TYPES:
            call_id = item.get("call_id")
            if call_id:
                outputs_by_id[str(call_id)].append(item)

    for i, it in enumerate(items):
        if not is_model_item(it):
            continue
        env: list[dict] = []
        if it.get("type") in {"function_call", "custom_tool_call"}:
            call_id = it.get("call_id") or it.get("id")
            if call_id:
                env = outputs_by_id.get(str(call_id), [])
            elif i + 1 < len(items) and items[i + 1].get("type") in ENV_ITEM_TYPES:
                env = [items[i + 1]]
        steps.append(Step(line_idx=call.idx, model=call.model, depth=i,
                          prefix=items[:i], action=it, env=env,
                          tools=call.tools))
    return steps


def all_steps(calls: list["Call"]) -> list[Step]:
    out: list[Step] = []
    for c in calls:
        out.extend(unroll(c))
    return out
