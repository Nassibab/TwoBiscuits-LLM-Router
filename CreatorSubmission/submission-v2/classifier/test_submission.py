import json

import labels
import recon


def test_parallel_outputs_are_paired_by_call_id():
    items = [
        {"type": "function_call", "call_id": "a", "name": "bash", "arguments": "{}"},
        {"type": "function_call", "call_id": "b", "name": "bash", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "a", "output": "A"},
        {"type": "function_call_output", "call_id": "b", "output": "B"},
    ]
    call = recon.Call(0, "gpt-5.6-sol", items, [], recon.prefix_hashes(items))
    steps = recon.unroll(call)
    assert [step.env[0]["output"] for step in steps] == ["A", "B"]


def test_custom_call_uses_input_payload_for_fabrication_check():
    action = {
        "type": "custom_tool_call", "name": "shell_command",
        "input": json.dumps({"cmd": "touch definitely_unique_file.xyz"}),
        "arguments": "not-json-and-must-not-be-read",
    }
    step = recon.Step(0, "gpt-5.6-sol", 0, action=action, env=[], tools=[])
    outcome = labels.step_outcome(step, {"shell_command"})
    assert outcome.malformed == 0
