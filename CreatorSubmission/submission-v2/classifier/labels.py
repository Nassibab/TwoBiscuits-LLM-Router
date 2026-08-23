"""Failure labels derived from the export's actual tool-output structure.

Chunk 01's tool outputs are structured JSON, not prose: 74% carry an
``exit_code`` and a further slice carries ``success``. Regexing prose was
leaving signal on the table (4.8% positives) and picking up false hits on
payloads that merely contain the word "error".

Measured over 10,422 tool outputs in chunk 01:

    exit_code != 0        424   4.07%     of which 124=timeout(67), 2=blocked(53),
                                          127=not-found(7), 143=killed(8)
    empty content         522   5.01%
    success: false         48   0.46%
    truncated output       74   0.71%
    error field            24   0.23%

One important exclusion: ``exit_code == 1`` with EMPTY content (28 cases) is
grep-style "no matches", which is a normal result, not a failure. Counting it
would poison the label with the most common benign shell idiom.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

TRACEBACK = re.compile(r"traceback|^\s*error:|\berror\b\s*:|exception\b", re.I | re.M)
PROSE_FAIL = re.compile(
    r"\b(traceback|command not found|no such file|permission denied|"
    r"is not recognized|unauthoriz|rate.?limit|timed? ?out)\b", re.I)
BLOCKED = re.compile(r"command blocked|blocked:", re.I)
TRUNCATED = re.compile(r"output too long", re.I)

TIMEOUT_CODES = {124, 143, "124", "143"}
NOTFOUND_CODES = {126, 127, "126", "127"}


@dataclass
class Outcome:
    failed: int = 0          # primary binary label
    timeout: int = 0
    blocked: int = 0         # policy/guardrail refusal — model's fault, recoverable
    notfound: int = 0        # hallucinated command / bad path
    empty: int = 0           # ran fine, returned nothing — soft signal
    truncated: int = 0       # output too large — a COST problem, not a failure
    malformed: int = 0       # bad tool name or unparseable arguments

    @property
    def severity(self) -> float:
        """Graded label for regression-style targets. Timeouts and not-found
        cost more than a plain non-zero exit because they burn a whole step."""
        if self.timeout or self.notfound or self.malformed:
            return 1.0
        if self.failed:
            return 0.8
        if self.blocked:
            return 0.6
        if self.empty:
            return 0.2
        return 0.0


def _parse(raw) -> dict | None:
    if isinstance(raw, dict):
        return raw
    try:
        d = json.loads(str(raw))
        return d if isinstance(d, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


def classify_output(raw) -> Outcome:
    o = Outcome()
    d = _parse(raw)
    text = str(raw)

    if d is None:                                     # plain-text payload
        if PROSE_FAIL.search(text[:2000]):
            o.failed = 1
            if re.search(r"timed? ?out", text[:2000], re.I):
                o.timeout = 1
        return o

    content = str(d.get("content", ""))
    code = d.get("exit_code", None)

    if code is not None and code not in (0, "0"):
        # grep-style "no match": exit 1 with nothing on stdout is a normal result
        if not (code in (1, "1") and content.strip() == ""):
            o.failed = 1
            if code in TIMEOUT_CODES:
                o.timeout = 1
            if code in NOTFOUND_CODES:
                o.notfound = 1
            if BLOCKED.search(content[:400]):
                o.blocked = 1

    if d.get("success") is False:
        o.failed = 1
    if d.get("error"):
        o.failed = 1
    if TRACEBACK.search(content[:1200]):
        o.failed = 1
    if TRUNCATED.search(content[:400]):
        o.truncated = 1
    if content.strip() == "" and not o.failed:
        o.empty = 1
    return o


def step_outcome(step, declared_tools: set) -> Outcome:
    """Outcome of one step: what the model emitted plus how the world replied."""
    o = Outcome()
    a = step.action
    if isinstance(a, dict) and a.get("type") in ("function_call", "custom_tool_call"):
        if a.get("name") not in declared_tools:
            o.malformed = 1
            o.failed = 1
        raw = a.get("input", "") if a.get("type") == "custom_tool_call" \
            else a.get("arguments", "")
        if isinstance(raw, str) and raw.strip():
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                o.malformed = 1
                o.failed = 1

    for e in step.env:
        # ONLY tool outputs carry an outcome. `step.env` also collects the
        # user/system messages that can follow an assistant turn, and scoring
        # those as tool results fires the prose regex on ordinary human text -
        # it produced 279 phantom failures on non-call steps before this guard.
        if not isinstance(e, dict) or e.get("type") not in (
                "function_call_output", "custom_tool_call_output"):
            continue
        r = classify_output(e.get("output", ""))
        o.failed |= r.failed
        o.timeout |= r.timeout
        o.blocked |= r.blocked
        o.notfound |= r.notfound
        o.empty |= r.empty
        o.truncated |= r.truncated
    return o


# ---------------------------------------------------------------------------
# family-neutral tool roles
# ---------------------------------------------------------------------------
#
# CRITICAL: raw tool names identify the model family perfectly in this export
# (bash/file_edit are Claude-only; shell_command/apply_patch GPT-only; zero
# ambiguous toolsets). Feeding `last_tool` to the classifier as a raw name would
# hand it the treatment label. Mapping to a canonical ROLE keeps the signal —
# "the last step ran a shell command" — while dropping the family fingerprint.

TOOL_ROLE = {
    "bash": "shell", "shell_command": "shell",
    "apply_patch": "patch", "file_edit": "patch", "file_write": "patch",
    "file_read": "read", "memory_search": "read",
    "view_image": "image",
    "wait_for_background_work": "wait",
    "coworker_send_slack_message": "chat_send",
    "coworker_send_msteams_message": "chat_send",
    "send_message_to_thread": "chat_send",
    "coworker_channel_history": "chat_read",
    "coworker_get_channel_reactions": "chat_read",
    "coworker_list_msteams_channels": "chat_read",
    "coworker_list_msteams_users": "chat_read",
    "coworker_slack_react": "chat_react",
    "coworker_msteams_react": "chat_react",
    "coworker_upload_to_slack": "xfer", "coworker_upload_to_channel": "xfer",
    "coworker_download_from_slack": "xfer",
    "coworker_download_from_channel": "xfer",
    "coworker_delete_channel_message": "chat_admin",
    "submit_draft": "submit", "submit_subagent_result": "submit",
    "coworker_display_ui_elements": "ui",
}

ROLES = ["shell", "patch", "read", "image", "wait", "chat_send", "chat_read",
         "chat_react", "xfer", "chat_admin", "submit", "ui", "other", "none"]

# roles whose invocation has effects outside the agent
IRREVERSIBLE_ROLES = {"shell", "patch", "chat_send", "xfer", "chat_admin", "submit"}


def role_of(tool_name: str | None) -> str:
    if tool_name is None:
        return "none"
    return TOOL_ROLE.get(tool_name, "other")


# ---------------------------------------------------------------------------
# silent failures  (ToolFailBench taxonomy, arXiv:2607.04686)
# ---------------------------------------------------------------------------
#
# Everything above this line only sees failures the ENVIRONMENT reported:
# non-zero exit codes, success:false, tracebacks. ToolFailBench shows that the
# dominant agent failure modes are invisible to that, because they all return
# exit_code 0:
#
#   Tool-Skip (TS)            required tool never called
#   Result-Ignore (RI)        tool called, result never used
#   Output-Fabrication (OF)   specifics asserted that no tool return supports
#   Unnecessary-Tool-Use(UTU) tool called on a task that did not need it
#
# Their measured magnitudes are large — Unnecessary-Tool-Use above 77% for some
# models, Result-Ignore median 12.2% in finance — so a label built only on
# exit codes is not merely incomplete, it is measuring a minority of failures.
#
# Three of the four are computable from a trace by LOOK-AHEAD, which is legal
# for a label and illegal for a feature. Tool-Skip needs a counterfactual
# ("some other model would have called a tool here") and is left out.

_WORD = re.compile(r"[A-Za-z0-9_./-]{4,}")
_SPECIFIC = re.compile(r"\b\d[\d,._:/-]{2,}\b")   # numbers, ids, timestamps, paths


def _tokens(text: str, cap: int = 4000) -> set:
    return set(_WORD.findall(str(text)[:cap]).__iter__())


def _emitted_text(step) -> str:
    a = step.action
    if not isinstance(a, dict):
        return ""
    return " ".join(str(a.get(k, "")) for k in
                    ("arguments", "input", "content", "summary"))


def _env_text(step) -> str:
    parts = []
    for e in step.env:
        if isinstance(e, dict) and e.get("type") in (
                "function_call_output", "custom_tool_call_output"):
            d = _parse(e.get("output", ""))
            parts.append(str(d.get("content", "")) if isinstance(d, dict)
                         else str(e.get("output", "")))
    return " ".join(parts)


def annotate_silent(line, lookahead: int = 3, min_result: int = 25,
                    use_ratio: float = 0.02) -> list[dict]:
    """Flag Result-Ignore / Unnecessary-Tool-Use / Output-Fabrication per step.

    LOOK-AHEAD. These are label annotations, never features - a router cannot
    see the future. Keep them strictly on the label side of the boundary.
    """
    emitted = [_tokens(_emitted_text(s)) for s in line]
    envtok = [_tokens(_env_text(s)) for s in line]
    raw_env = [_env_text(s) for s in line]

    # everything the agent could legitimately ground a specific claim in
    grounded: set = set()
    out = []
    for i, s in enumerate(line):
        flags = {"result_ignored": 0, "unnecessary": 0, "fabricated": 0}
        future: set = set()
        for j in range(i + 1, min(i + 1 + lookahead, len(line))):
            future |= emitted[j]

        if envtok[i] and len(envtok[i]) >= min_result:
            used = len(envtok[i] & future) / len(envtok[i])
            if used < use_ratio:
                flags["result_ignored"] = 1
                # a call whose result is never used AND which duplicates an
                # earlier call is redundant work, not just an ignored result
                if any(emitted[i] and emitted[i] == emitted[k] for k in range(i)):
                    flags["unnecessary"] = 1

        # specifics asserted with nothing in the trace to support them
        a = s.action
        if isinstance(a, dict) and a.get("type") == "message":
            spec = set(_SPECIFIC.findall(_emitted_text(s)[:4000]))
            if spec:
                unsupported = {t for t in spec if t not in grounded}
                if len(unsupported) / len(spec) > 0.5 and len(spec) >= 3:
                    flags["fabricated"] = 1

        grounded |= envtok[i]
        grounded |= set(_SPECIFIC.findall(raw_env[i][:4000]))
        out.append(flags)
    return out
