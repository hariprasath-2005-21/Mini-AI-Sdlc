"""Unit and integration tests for Mini AI SDLC Agent workflows.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.evaluator_agent import (
    MAX_OPTIMIZATION_ITERATIONS,
    parse_evaluation,
    run_evaluator_optimizer,
)
from agents.prompt_chaining import run_prompt_chaining
from agents.router_agent import route_request
from utils.llm_client import LLMClient
from utils.workflow_runner import run_sdlc_workflow

STUDENT_PROMPT = (
    "Build a student management system that allows users to register, log in, "
    "add student details, update student information, and delete student records."
)


class StubLLMClient(LLMClient):
    """Deterministic stub client returning scripted responses in sequence."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []
        self.demo_mode = True
        self.model = "stub-model"

    def ask(self, prompt: str, system: str = "", max_tokens: int = 2000) -> str:
        self.calls.append(prompt)
        if not self._responses:
            raise AssertionError("StubLLMClient ran out of scripted responses.")
        return self._responses.pop(0)


class TestRoutingAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.client = LLMClient(demo_mode=True)

    def test_routes_new_feature(self) -> None:
        result = route_request(self.client, STUDENT_PROMPT)
        self.assertEqual(result.category, "New Feature")
        self.assertTrue(result.recommendations)

    def test_routes_bug_fix(self) -> None:
        result = route_request(self.client, "Fix login crash returning 500 error on empty password.")
        self.assertEqual(result.category, "Bug Fix")

    def test_routes_documentation(self) -> None:
        result = route_request(self.client, "Write API documentation and README guide for endpoints.")
        self.assertEqual(result.category, "Documentation")

    def test_empty_request_raises(self) -> None:
        with self.assertRaises(ValueError):
            route_request(self.client, "   ")


class TestPromptChainingAgent(unittest.TestCase):
    def test_chaining_passes_outputs_sequentially(self) -> None:
        stub = StubLLMClient(
            [
                "ANALYSIS_TOKEN",
                "REQUIREMENTS_TOKEN",
                "PLAN_TOKEN",
            ]
        )
        routing = route_request(LLMClient(demo_mode=True), STUDENT_PROMPT)
        result = run_prompt_chaining(stub, STUDENT_PROMPT, routing)

        self.assertEqual(result.analysis, "ANALYSIS_TOKEN")
        self.assertEqual(result.requirements, "REQUIREMENTS_TOKEN")
        self.assertEqual(result.development_plan, "PLAN_TOKEN")
        # Verify Stage 1 output was passed into Stage 2, and Stage 2 into Stage 3
        self.assertIn("ANALYSIS_TOKEN", stub.calls[1])
        self.assertIn("REQUIREMENTS_TOKEN", stub.calls[2])


class TestEvaluatorOptimizerAgent(unittest.TestCase):
    def test_parse_evaluation_json(self) -> None:
        raw = json.dumps(
            {
                "score": 8.4,
                "criteria": {"accuracy": 8, "completeness": 8.5, "clarity": 9, "practicality": 8},
                "weaknesses": ["Minor detail"],
                "feedback": "Looks solid.",
            }
        )
        score, criteria, weaknesses, feedback = parse_evaluation(raw)
        self.assertEqual(score, 8.4)
        self.assertEqual(criteria["clarity"], 9.0)
        self.assertEqual(weaknesses, ["Minor detail"])
        self.assertEqual(feedback, "Looks solid.")

    def test_stops_immediately_when_score_meets_threshold(self) -> None:
        high_score = json.dumps(
            {"score": 8.6, "criteria": {}, "weaknesses": [], "feedback": "Strong plan."}
        )
        stub = StubLLMClient([high_score])
        result = run_evaluator_optimizer(stub, "Initial plan", "New Feature")
        self.assertEqual(result.iterations_run, 0)
        self.assertTrue(result.passed_threshold)
        self.assertEqual(len(result.history), 1)

    def test_caps_optimization_at_two_iterations(self) -> None:
        low_score = json.dumps(
            {"score": 5.5, "criteria": {}, "weaknesses": ["Missing details"], "feedback": "Improve."}
        )
        stub = StubLLMClient(
            [
                low_score,      # Initial evaluation
                "Revised v1",   # Optimization round 1
                low_score,      # Re-evaluation round 1
                "Revised v2",   # Optimization round 2
                low_score,      # Re-evaluation round 2 (stops here!)
            ]
        )
        result = run_evaluator_optimizer(stub, "Draft v0", "New Feature", max_iterations=5)
        self.assertEqual(result.iterations_run, MAX_OPTIMIZATION_ITERATIONS)
        self.assertEqual(result.final_plan, "Revised v2")
        self.assertFalse(result.passed_threshold)
        self.assertEqual(len(result.history), 3)


class TestEndToEndWorkflow(unittest.TestCase):
    def test_student_management_demo_workflow(self) -> None:
        client = LLMClient(demo_mode=True)
        result = run_sdlc_workflow(STUDENT_PROMPT, client=client)

        self.assertEqual(result.routing.category, "New Feature")
        self.assertTrue(result.chaining.analysis)
        self.assertTrue(result.chaining.requirements)
        self.assertTrue(result.chaining.development_plan)
        self.assertLess(result.evaluation.initial_score, 8.0)
        self.assertGreaterEqual(result.evaluation.final_score, 8.0)
        self.assertEqual(result.evaluation.iterations_run, 1)
        self.assertIn("Final Improved Development Plan", result.to_markdown())


if __name__ == "__main__":
    unittest.main()
