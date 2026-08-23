#!/usr/bin/env python3
"""Unit tests for evaluation plumbing and deterministic splitting."""

import unittest

from evaluate_router import deterministic_splits
from quality_gate import execution_metrics


class EvaluationTests(unittest.TestCase):
    def test_custom_tool_payload_repeats_are_diagnostic_only(self):
        request = {"input": [
            {"type": "custom_tool_call", "name": "apply_patch", "input": "same"},
            {"type": "custom_tool_call", "name": "apply_patch", "input": "same"},
            {"type": "custom_tool_call_output", "output": '{"success": true}'},
        ]}
        metrics = execution_metrics(request)
        self.assertEqual(metrics["exact_nonpolling_repeats"], 1)
        self.assertEqual(metrics["Y_execution"], 1)

    def test_polling_repetition_is_excluded_from_diagnostic(self):
        request = {"input": [
            {"type": "function_call", "name": "wait_for_background_work", "arguments": "{}"},
            {"type": "function_call", "name": "wait_for_background_work", "arguments": "{}"},
        ]}
        self.assertEqual(execution_metrics(request)["exact_nonpolling_repeats"], 0)

    def test_nonzero_exit_fails_execution(self):
        request = {"input": [
            {"type": "function_call_output", "output": '{"exit_code": 1}'},
        ]}
        metrics = execution_metrics(request)
        self.assertEqual(metrics["Y_execution"], 0)
        self.assertEqual(metrics["Q_execution"], 0.0)

    def test_split_is_clustered_complete_and_deterministic(self):
        first = deterministic_splits(1000)
        second = deterministic_splits(1000)
        self.assertEqual(first, second)
        self.assertEqual(len(first["public_half_a"]), 500)
        self.assertEqual(len(first["public_half_b"]), 500)
        self.assertFalse(first["public_half_a"] & first["public_half_b"])
        self.assertEqual(first["public_half_a"] | first["public_half_b"], first["public_all"])


if __name__ == "__main__":
    unittest.main()
