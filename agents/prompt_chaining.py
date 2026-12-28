"""Pattern 1: Prompt Chaining Agent.

Executes a sequential 3-stage pipeline where each stage's output feeds into the next:
  Stage 1: Analyze the user's software development request.
  Stage 2: Extract requirements and objectives.
  Stage 3: Generate a structured development plan.
"""

from __future__ import annotations

from dataclasses import dataclass

from agents.router_agent import RoutingResult
from utils.llm_client import LLMClient


@dataclass
class ChainingResult:
    analysis: str
    requirements: str
    development_plan: str


def run_prompt_chaining(
    client: LLMClient, user_request: str, routing: RoutingResult
) -> ChainingResult:
    """Run all three sequential prompt chaining stages."""
    if not user_request or not user_request.strip():
        raise ValueError("User request must not be empty.")

    category_context = (
        f"Routed Category: {routing.category}\n"
        f"Specialized Guidance: {routing.specialized_prompt}"
    )

    # Stage 1: Analyze the request
    analysis = client.ask(
        system="You are a senior software analyst performing Stage 1: Request Analysis.",
        prompt=f"""Perform **Stage 1: Request Analysis** for the task below.

{category_context}

Include:
- Request summary
- Target users / stakeholders
- Key scope boundaries and technical constraints

User request: {user_request.strip()}
""",
        max_tokens=1200,
    )

    # Stage 2: Extract requirements and objectives (uses Stage 1 output)
    requirements = client.ask(
        system="You are a software business analyst performing Stage 2: Requirements & Objectives.",
        prompt=f"""Perform **Stage 2: Requirements and Objectives** using the Stage 1 analysis below.

{category_context}

Extract:
- Clear project objectives
- Functional requirements (numbered and specific)
- Non-functional requirements (security, reliability, usability, performance)

Stage 1 Analysis:
{analysis}
""",
        max_tokens=1500,
    )

    # Stage 3: Generate a structured development plan (uses Stage 2 output)
    development_plan = client.ask(
        system="You are a software architect performing Stage 3: Structured Development Plan.",
        prompt=f"""Perform **Stage 3: Structured Development Plan** based on the requirements below.

{category_context}

Generate a practical, structured development plan including:
- Architecture overview
- Data model / key components
- Ordered implementation milestones
- Basic testing and documentation steps

Stage 2 Requirements & Objectives:
{requirements}
""",
        max_tokens=1800,
    )

    return ChainingResult(
        analysis=analysis,
        requirements=requirements,
        development_plan=development_plan,
    )
