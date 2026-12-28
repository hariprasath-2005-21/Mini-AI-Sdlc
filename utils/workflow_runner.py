"""Workflow orchestrator combining Routing, Prompt Chaining, and Evaluator-Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from agents.evaluator_agent import (
    MAX_OPTIMIZATION_ITERATIONS,
    SCORE_THRESHOLD,
    EvaluatorOptimizerResult,
    run_evaluator_optimizer,
)
from agents.prompt_chaining import ChainingResult, run_prompt_chaining
from agents.router_agent import RoutingResult, route_request
from utils.llm_client import LLMClient


@dataclass
class WorkflowResult:
    user_request: str
    mode_label: str
    routing: RoutingResult
    chaining: ChainingResult
    evaluation: EvaluatorOptimizerResult

    def to_markdown(self) -> str:
        """Export the complete workflow report as Markdown."""
        recs = "\n".join(f"- {r}" for r in self.routing.recommendations)
        return (
            "# Mini AI SDLC Agent — Development Plan\n\n"
            f"- **Detected Category (Routing):** {self.routing.category} ({self.routing.confidence} confidence)\n"
            f"- **Execution Mode:** {self.mode_label}\n"
            f"- **Initial Evaluation Score:** {self.evaluation.initial_score}/10\n"
            f"- **Final Evaluation Score:** {self.evaluation.final_score}/10\n"
            f"- **Optimization Iterations:** {self.evaluation.iterations_run}\n\n"
            "## User Request\n\n"
            f"> {self.user_request}\n\n"
            "## Routing Recommendations\n\n"
            f"{recs}\n\n"
            "## Final Improved Development Plan\n\n"
            f"{self.evaluation.final_plan}\n"
        )


def run_sdlc_workflow(
    user_request: str,
    client: Optional[LLMClient] = None,
    threshold: float = SCORE_THRESHOLD,
    max_iterations: int = MAX_OPTIMIZATION_ITERATIONS,
    on_progress: Optional[Callable[[str], None]] = None,
) -> WorkflowResult:
    """Execute Routing -> Prompt Chaining -> Evaluator-Optimizer end to end."""
    llm = client or LLMClient()

    def _notify(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    _notify("Running Pattern 2: Routing — classifying task category...")
    routing = route_request(llm, user_request)

    _notify("Running Pattern 1: Prompt Chaining — analyzing, extracting requirements, and planning...")
    chaining = run_prompt_chaining(llm, user_request, routing)

    _notify("Running Pattern 3: Evaluator-Optimizer — scoring and refining plan...")
    evaluation = run_evaluator_optimizer(
        llm,
        initial_plan=chaining.development_plan,
        category=routing.category,
        threshold=threshold,
        max_iterations=max_iterations,
    )

    _notify("Workflow complete!")
    return WorkflowResult(
        user_request=user_request.strip(),
        mode_label=llm.mode_label,
        routing=routing,
        chaining=chaining,
        evaluation=evaluation,
    )
