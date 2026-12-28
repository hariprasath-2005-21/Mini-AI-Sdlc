"""Pattern 3: Evaluator-Optimizer Agent.

Evaluates a generated development plan across four criteria:
  - Accuracy
  - Completeness
  - Clarity
  - Practicality

Produces a score out of 10, weaknesses, and actionable feedback.
Automatically refines the plan when score < 8, up to a maximum of 2 iterations.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List

from utils.llm_client import LLMClient

SCORE_THRESHOLD = 8.0
MAX_OPTIMIZATION_ITERATIONS = 2


@dataclass
class EvaluationRecord:
    iteration: int  # 0 = initial evaluation, 1..2 = post-optimization evaluations
    score: float
    criteria: Dict[str, float]
    weaknesses: List[str]
    feedback: str
    plan_snapshot: str
    optimized: bool = False


@dataclass
class EvaluatorOptimizerResult:
    initial_score: float
    final_score: float
    iterations_run: int
    passed_threshold: bool
    final_plan: str
    history: List[EvaluationRecord] = field(default_factory=list)


def parse_evaluation(raw: str) -> tuple[float, Dict[str, float], List[str], str]:
    """Parse JSON evaluation safely with regex fallback."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            score = float(data.get("score", 7.0))
            score = max(0.0, min(10.0, round(score, 1)))

            raw_criteria = data.get("criteria") or {}
            criteria = {}
            for key in ("accuracy", "completeness", "clarity", "practicality"):
                if key in raw_criteria:
                    try:
                        criteria[key] = max(0.0, min(10.0, round(float(raw_criteria[key]), 1)))
                    except (TypeError, ValueError):
                        pass

            weaknesses_raw = data.get("weaknesses")
            if isinstance(weaknesses_raw, list):
                weaknesses = [str(w).strip() for w in weaknesses_raw if str(w).strip()]
            else:
                weaknesses = []

            feedback = str(data.get("feedback", "")).strip()
            return score, criteria, weaknesses, feedback
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # Regex fallback if model returned prose with a score like "7.5/10"
    score_match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*10", raw)
    score = float(score_match.group(1)) if score_match else 7.0
    score = max(0.0, min(10.0, round(score, 1)))
    return score, {}, [], raw.strip()


def _evaluate_plan(client: LLMClient, plan: str, category: str) -> tuple[float, Dict[str, float], List[str], str]:
    system = (
        "You are a strict software engineering evaluator. Assess development plans objectively "
        "for accuracy, completeness, clarity, and practicality."
    )
    prompt = f"""Evaluate this software development plan (Category: {category}).

Score each criterion from 0 to 10 and provide an overall score out of 10.
Be strict and constructive: only assign >= 8.0 when security, edge cases, acceptance criteria,
and implementation steps are concrete and complete.

Return strictly valid JSON:
{{
  "score": 7.2,
  "criteria": {{
    "accuracy": 7.5,
    "completeness": 6.5,
    "clarity": 8.0,
    "practicality": 6.8
  }},
  "weaknesses": [
    "Specific weakness 1",
    "Specific weakness 2"
  ],
  "feedback": "Concise, actionable guidance to improve the plan."
}}

Plan to evaluate:
{plan}
"""
    raw = client.ask(prompt, system=system, max_tokens=900)
    return parse_evaluation(raw)


def _optimize_plan(
    client: LLMClient,
    current_plan: str,
    weaknesses: List[str],
    feedback: str,
    iteration: int,
) -> str:
    weaknesses_text = "\n".join(f"- {w}" for w in weaknesses) if weaknesses else "- Address evaluator feedback."
    system = (
        "You are a principal software architect acting as an Optimizer. "
        "Improve the development plan by directly addressing every evaluator weakness."
    )
    prompt = f"""Improve the development plan below based on the evaluator's review.
Keep all strong parts of the original plan, incorporate every fix cleanly, and organize the
result with clear Markdown headings.

Label the new improvements section as: `## Refinements Applied (Refinement Round {iteration})`.

Current Plan:
{current_plan}

Weaknesses Identified:
{weaknesses_text}

Evaluator Feedback:
{feedback}

Return the complete improved development plan in Markdown.
"""
    return client.ask(prompt, system=system, max_tokens=2200)


def run_evaluator_optimizer(
    client: LLMClient,
    initial_plan: str,
    category: str,
    threshold: float = SCORE_THRESHOLD,
    max_iterations: int = MAX_OPTIMIZATION_ITERATIONS,
) -> EvaluatorOptimizerResult:
    """Evaluate the plan and automatically refine it when score < threshold (max 2 iterations)."""
    capped_max = min(max(0, int(max_iterations)), MAX_OPTIMIZATION_ITERATIONS)
    current_plan = initial_plan
    history: List[EvaluationRecord] = []

    score, criteria, weaknesses, feedback = _evaluate_plan(client, current_plan, category)
    history.append(
        EvaluationRecord(
            iteration=0,
            score=score,
            criteria=criteria,
            weaknesses=weaknesses,
            feedback=feedback,
            plan_snapshot=current_plan,
            optimized=False,
        )
    )
    initial_score = score
    iterations_run = 0

    while score < threshold and iterations_run < capped_max:
        iterations_run += 1
        current_plan = _optimize_plan(client, current_plan, weaknesses, feedback, iterations_run)
        score, criteria, weaknesses, feedback = _evaluate_plan(client, current_plan, category)
        history.append(
            EvaluationRecord(
                iteration=iterations_run,
                score=score,
                criteria=criteria,
                weaknesses=weaknesses,
                feedback=feedback,
                plan_snapshot=current_plan,
                optimized=True,
            )
        )

    return EvaluatorOptimizerResult(
        initial_score=initial_score,
        final_score=score,
        iterations_run=iterations_run,
        passed_threshold=score >= threshold,
        final_plan=current_plan,
        history=history,
    )
