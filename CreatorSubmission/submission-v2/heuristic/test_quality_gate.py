#!/usr/bin/env python3
"""Unit tests for the shared quality outcome and pre-call gate."""

import unittest

from quality_gate import (
    execution_metrics,
    failure_components,
    quality_gate,
    repeat_streak,
)


def request_with(items):
    return {"model": "gpt-5.6-sol", "tools": [], "input": items}


SUPPORT = {
    "gpt-5.6-sol": 100,
    "gpt-5.6-terra": 100,
    "claude-sonnet-5": 100,
}


class QualityOutcomeTests(unittest.TestCase):
    def test_all_structured_failure_components(self):
        component = failure_components({
            "exit_code": 2,
            "success": False,
            "error": "bad",
            "content": "Traceback (most recent call last)",
        })
        self.assertTrue(component.exit_nonzero)
        self.assertTrue(component.success_false)
        self.assertTrue(component.error_field)
        self.assertTrue(component.traceback)
        self.assertTrue(component.failed)

    def test_success_with_word_error_is_not_a_failure(self):
        component = failure_components({
            "exit_code": 0,
            "success": True,
            "content": "0 errors found",
        })
        self.assertFalse(component.failed)

    def test_plain_text_exit_code_is_recognized(self):
        self.assertTrue(failure_components("exit_code: 1").failed)

    def test_execution_metric_is_strict(self):
        request = request_with([
            {"type": "function_call_output", "output": '{"exit_code": 0}'},
            {"type": "custom_tool_call_output", "output": '{"success": false}'},
        ])
        metrics = execution_metrics(request)
        self.assertEqual(metrics["n_structured_failures"], 1)
        self.assertEqual(metrics["Y_execution"], 0)
        self.assertEqual(metrics["Q_execution"], 0.5)


class QualityGateTests(unittest.TestCase):
    def test_clean_supported_same_family_target_passes(self):
        decision = quality_gate(
            request_with([]), "gpt-5.6-sol", "gpt-5.6-terra", SUPPORT
        )
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.reason, "quality_gate_passed")

    def test_cross_family_is_rejected(self):
        decision = quality_gate(
            request_with([]), "gpt-5.6-sol", "claude-sonnet-5", SUPPORT
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "cross_family")

    def test_thin_target_support_is_rejected(self):
        decision = quality_gate(
            request_with([]), "gpt-5.6-sol", "gpt-5.6-terra",
            {"gpt-5.6-terra": 49},
        )
        self.assertEqual(decision.reason, "insufficient_target_support")

    def test_error_starts_recovery_lock(self):
        request = request_with([
            {"type": "function_call_output", "output": '{"exit_code": 1}'},
        ])
        decision = quality_gate(
            request, "gpt-5.6-sol", "gpt-5.6-terra", SUPPORT
        )
        self.assertEqual(decision.reason, "recovery_lock")

    def test_four_same_role_calls_are_rejected(self):
        request = request_with([
            {"type": "function_call", "name": "shell_command", "arguments": str(i)}
            for i in range(4)
        ])
        self.assertEqual(repeat_streak(request), 4)
        decision = quality_gate(
            request, "gpt-5.6-sol", "gpt-5.6-terra", SUPPORT
        )
        self.assertEqual(decision.reason, "repeat_streak")

    def test_wait_streak_does_not_trigger_repeat_gate(self):
        request = request_with([
            {"type": "function_call", "name": "wait_for_work", "arguments": "{}"}
            for _ in range(5)
        ])
        self.assertEqual(repeat_streak(request), 0)
        self.assertTrue(quality_gate(
            request, "gpt-5.6-sol", "gpt-5.6-terra", SUPPORT
        ).allowed)

    def test_image_parity_is_rejected(self):
        request = request_with([{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_image", "image_url": "redacted"}],
        }])
        decision = quality_gate(
            request, "gpt-5.6-sol", "gpt-5.6-terra", SUPPORT
        )
        self.assertEqual(decision.reason, "image_parity_unvalidated")


if __name__ == "__main__":
    unittest.main()
