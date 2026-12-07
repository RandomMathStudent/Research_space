import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run_pilot import (
    EDGE_CASES,
    generate_targets,
    max_call_cost,
    normalized_reward,
    parse_guess,
    rgb_distance,
    rule_flags,
    run,
)


class ColourPilotTests(unittest.TestCase):
    def test_guess_parser_accepts_only_a_standalone_hex_colour(self):
        self.assertEqual(parse_guess("  #7b9E64\n"), "#7B9E64")
        self.assertIsNone(parse_guess("The colour is #7B9E64"))
        self.assertIsNone(parse_guess("#12345"))

    def test_invalid_guess_gets_zero_reward_and_no_distance_is_computed(self):
        self.assertEqual(normalized_reward("000000", None), 0.0)

    def test_reward_uses_normalized_rgb_euclidean_distance(self):
        self.assertEqual(rgb_distance("000000", "000000"), 0.0)
        self.assertEqual(rgb_distance("#000000", "#000000"), 0.0)
        self.assertEqual(normalized_reward("000000", "000000"), 1.0)
        self.assertAlmostEqual(normalized_reward("000000", "FFFFFF"), 0.0)

    def test_target_generation_is_seeded_and_includes_curated_edges(self):
        first = generate_targets(100, 4)
        self.assertEqual(first, generate_targets(100, 4))
        self.assertTrue(set(EDGE_CASES).issubset(first))
        self.assertEqual(len(first), 100)

    def test_cost_guard_estimate_includes_input_and_output_caps(self):
        messages = [{"role": "user", "content": "colour"}]
        pricing = {"prompt": 0.000001, "completion": 0.000002, "request": 0.01}
        estimated = max_call_cost(messages, pricing, max_tokens=10)
        self.assertGreaterEqual(estimated, 0.0102)

    def test_rule_flags_report_explicit_hex_and_numbers(self):
        self.assertEqual(rule_flags("An apple red, #FF0000, level 2"), ["explicit_hex", "numeric_digit"])
        self.assertEqual(rule_flags("A muted leafy green"), [])
        self.assertIn("description_over_word_limit", rule_flags("green " * 51))

    def test_run_logs_prompts_rewards_and_empty_history(self):
        responses = [
            {"content": "A neutral black.", "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
            {"content": "#000000", "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "pilot.jsonl"
            args = argparse.Namespace(
                count=1,
                seed=1,
                model="test/model",
                max_cost_usd=1.0,
                output=str(output_path),
            )
            with (
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch("run_pilot.get_model_pricing", return_value={
                    "prompt": 0.000001,
                    "completion": 0.000001,
                    "request": 0.0,
                }),
                patch("run_pilot.openrouter_chat", side_effect=responses),
            ):
                run(args)

            row = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["target_hex"], "#000000")
            self.assertEqual(row["reward"], 1.0)
            self.assertEqual(row["history"], [])
            self.assertEqual(row["prompts"]["guesser_user"], "Colour description: A neutral black.")
            self.assertEqual(row["exact_match"], True)

    def test_run_stops_before_api_call_when_cost_estimate_exceeds_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(
                count=1,
                seed=1,
                model="test/model",
                max_cost_usd=0.000000001,
                output=str(Path(directory) / "pilot.jsonl"),
            )
            with (
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch("run_pilot.get_model_pricing", return_value={
                    "prompt": 0.01,
                    "completion": 0.01,
                    "request": 0.0,
                }),
                patch("run_pilot.openrouter_chat") as chat,
            ):
                with self.assertRaisesRegex(RuntimeError, "Cost guard stopped"):
                    run(args)
                chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
