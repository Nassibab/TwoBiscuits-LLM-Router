#!/usr/bin/env python3
"""Standard-library tests for the quality-gated cache-aware router."""

import unittest

from cache_aware_router import MODEL_IDS, route_calls
from cost_model_v2 import marginal_call_cost_detail, trajectory_cost_detail


def growing_calls(tool_size=6000, changed_tools=False):
    tools = [{"type": "function", "name": "lookup", "description": "x" * tool_size}]
    first = {
        "model": "gpt-5.6-sol",
        "tools": tools,
        "input": [{"type": "message", "role": "user", "content": "start"}],
    }
    second = {
        "model": first["model"],
        "tools": ([{"type": "function", "name": "other", "description": "y" * tool_size}]
                  if changed_tools else tools),
        "input": first["input"] + [
            {"type": "function_call", "name": "lookup", "arguments": "{}"},
            {"type": "function_call_output", "output": "ok"},
        ],
    }
    third = {
        "model": first["model"],
        "tools": second["tools"],
        "input": second["input"] + [
            {"type": "function_call", "name": "lookup", "arguments": "{\"n\": 2}"},
            {"type": "function_call_output", "output": "ok"},
        ],
    }
    return [first, second, third]


class CacheAwareRouterTests(unittest.TestCase):
    def test_first_model_is_locked_and_only_one_switch_occurs(self):
        calls = growing_calls()
        result = route_calls(calls, "gpt-5.6-sol")
        self.assertEqual(result.route[0], "gpt-5.6-sol")
        self.assertLessEqual(sum(
            a != b for a, b in zip(result.route, result.route[1:])
        ), 1)
        self.assertEqual(len(result.route), len(calls))

    def test_all_nine_models_are_available(self):
        self.assertEqual(len(MODEL_IDS), 9)
        self.assertEqual(len(set(MODEL_IDS)), 9)

    def test_exact_prefix_stay_reads_cache(self):
        calls = growing_calls()
        detail = marginal_call_cost_detail(
            calls[1], "gpt-5.6-sol", calls[0], "gpt-5.6-sol"
        )
        self.assertGreater(detail.estimated_cache_read_tokens, 0)
        self.assertEqual(detail.cache_hit_calls, 1)

    def test_tool_change_forces_cache_miss(self):
        calls = growing_calls(changed_tools=True)
        detail = marginal_call_cost_detail(
            calls[1], "gpt-5.6-sol", calls[0], "gpt-5.6-sol"
        )
        self.assertEqual(detail.estimated_cache_read_tokens, 0)
        self.assertEqual(detail.cache_miss_calls, 1)

    def test_accounting_identity(self):
        calls = growing_calls()
        result = route_calls(calls, "gpt-5.6-sol")
        detail = trajectory_cost_detail(calls, result.route)
        accounted = (
            detail.estimated_cache_read_tokens
            + detail.estimated_cache_write_tokens
            + detail.estimated_regular_input_tokens
        )
        self.assertEqual(accounted, detail.estimated_input_tokens)

    def test_no_cheaper_candidate_means_stay(self):
        calls = growing_calls()
        result = route_calls(calls, "gpt-5.6-luna")
        self.assertEqual(result.route, ["gpt-5.6-luna"] * len(calls))
        self.assertIsNone(result.switch_index)

    def test_supported_same_family_candidate_can_switch(self):
        calls = growing_calls()
        result = route_calls(
            calls,
            "gpt-5.6-sol",
            candidate_models=("gpt-5.6-luna",),
            model_support={"gpt-5.6-luna": 50},
        )
        self.assertEqual(result.selected_target, "gpt-5.6-luna")
        self.assertEqual(result.switch_decision["decision"], "switch")

    def test_unknown_support_keeps_current_model(self):
        calls = growing_calls()
        result = route_calls(
            calls,
            "gpt-5.6-sol",
            candidate_models=("gpt-5.6-luna",),
        )
        self.assertIsNone(result.switch_index)
        self.assertTrue(result.quality_rejections)
        self.assertEqual(
            result.quality_rejections[0]["reason"],
            "insufficient_target_support",
        )


if __name__ == "__main__":
    unittest.main()
