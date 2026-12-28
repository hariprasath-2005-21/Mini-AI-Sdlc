"""Pattern 2: Routing Agent.

Classifies an incoming software development request into one of three categories:
  - Bug Fix
  - New Feature
  - Documentation

Selects a category-specific specialized prompt focus and recommendations.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import List

from utils.llm_client import LLMClient

VALID_CATEGORIES = ("Bug Fix", "New Feature", "Documentation")

SPECIALIZED_PROMPTS = {
    "Bug Fix": (
        "Focus on root-cause analysis, minimal reproduction steps, safe targeted fixes, "
        "regression testing, and rollback considerations."
    ),
    "New Feature": (
        "Focus on user stories, data modeling, API/UI design, security & validation, "
        "incremental milestones, and automated test coverage."
    ),
    "Documentation": (
        "Focus on target audience, clear structure, verified usage examples, configuration "
        "references, troubleshooting guides, and maintainability."
    ),
}

DEFAULT_RECOMMENDATIONS = {
    "Bug Fix": [
        "Reproduce the bug reliably with a minimal test case.",
        "Isolate the root cause before modifying production logic.",
        "Add a regression test to prevent recurrence.",
    ],
    "New Feature": [
        "Define clear functional and non-functional requirements first.",
        "Design data models, API contracts, and auth boundaries up front.",
        "Break implementation into testable, vertically sliced milestones.",
    ],
    "Documentation": [
        "Organize docs from quickstart to detailed reference.",
        "Include tested code snippets and environment setup instructions.",
        "Document common errors and troubleshooting steps.",
    ],
}


@dataclass
class RoutingResult:
    category: str
    confidence: str
    reasoning: str
    specialized_prompt: str
    recommendations: List[str] = field(default_factory=list)


def _parse_routing_response(raw: str) -> tuple[str, str, str, List[str]]:
    """Parse JSON routing response safely with resilient fallback."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            raw_cat = str(data.get("category", "")).strip()
            category = next(
                (c for c in VALID_CATEGORIES if c.lower() == raw_cat.lower()),
                "",
            )
            if category:
                confidence = str(data.get("confidence", "Medium")).strip() or "Medium"
                reasoning = str(data.get("reasoning", "")).strip() or f"Classified as {category}."
                recs = data.get("recommendations")
                if isinstance(recs, list) and recs:
                    recommendations = [str(item).strip() for item in recs if str(item).strip()]
                else:
                    recommendations = list(DEFAULT_RECOMMENDATIONS[category])
                return category, confidence, reasoning, recommendations
        except json.JSONDecodeError:
            pass

    lower = raw.lower()
    if "bug" in lower:
        category = "Bug Fix"
    elif "doc" in lower:
        category = "Documentation"
    else:
        category = "New Feature"

    return (
        category,
        "Medium",
        f"Fallback classification based on response text: classified as {category}.",
        list(DEFAULT_RECOMMENDATIONS[category]),
    )


def route_request(client: LLMClient, user_request: str) -> RoutingResult:
    """Classify the request and attach category-specific routing guidance."""
    if not user_request or not user_request.strip():
        raise ValueError("User request must not be empty.")

    system = (
        "You are an expert AI SDLC Routing Agent. Classify software development requests "
        "into exactly one category: 'Bug Fix', 'New Feature', or 'Documentation'."
    )
    prompt = f"""Classify the user's software development request into EXACTLY ONE of:
- Bug Fix
- New Feature
- Documentation

Return strictly valid JSON with these keys:
{{
  "category": "Bug Fix | New Feature | Documentation",
  "confidence": "High | Medium | Low",
  "reasoning": "One concise sentence explaining why this category fits best.",
  "recommendations": [
    "Category-specific recommendation 1",
    "Category-specific recommendation 2",
    "Category-specific recommendation 3"
  ]
}}

User request: {user_request.strip()}
"""
    raw = client.ask(prompt, system=system, max_tokens=500)
    category, confidence, reasoning, recommendations = _parse_routing_response(raw)

    return RoutingResult(
        category=category,
        confidence=confidence,
        reasoning=reasoning,
        specialized_prompt=SPECIALIZED_PROMPTS[category],
        recommendations=recommendations,
    )
