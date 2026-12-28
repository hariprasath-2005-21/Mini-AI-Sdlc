"""Anthropic Claude API client with safe .env loading and optional offline Demo Mode.

Supports live calls through the official `anthropic` Python SDK while keeping
the application runnable out of the box (Demo Mode) when no API key is present.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None


def _load_env_file(env_path: Optional[Path] = None) -> None:
    """Load environment variables from .env without overriding existing ones."""
    path = env_path or (Path(__file__).resolve().parent.parent / ".env")
    if not path.is_file():
        return
    if load_dotenv is not None:
        load_dotenv(dotenv_path=path, override=False)
        return
    # Lightweight fallback if python-dotenv is not installed yet
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class LLMClient:
    """Thin wrapper around the Anthropic Messages API with offline Demo Mode."""

    DEFAULT_MODEL = "claude-3-5-sonnet-latest"

    def __init__(self, demo_mode: Optional[bool] = None, model: Optional[str] = None) -> None:
        _load_env_file()
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        self.model = (model or os.getenv("ANTHROPIC_MODEL") or self.DEFAULT_MODEL).strip()

        if demo_mode is None:
            # Automatically use Demo Mode if key or SDK is unavailable
            self.demo_mode = not (self.api_key and Anthropic is not None)
        else:
            self.demo_mode = bool(demo_mode)

        self._client = None
        if not self.demo_mode:
            if Anthropic is None:
                raise RuntimeError(
                    "The 'anthropic' package is not installed. Run: pip install -r requirements.txt"
                )
            if not self.api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY is missing. Add it to your .env file or enable Demo Mode."
                )
            self._client = Anthropic(api_key=self.api_key)

    @property
    def mode_label(self) -> str:
        return "Demo Mode (Simulated)" if self.demo_mode else f"Live Claude ({self.model})"

    def ask(self, prompt: str, system: str = "", max_tokens: int = 2000) -> str:
        """Send a prompt to Anthropic Claude (or Demo Mode simulator) and return text."""
        if self.demo_mode:
            return self._demo_response(prompt, system)

        try:
            kwargs: dict = {
                "model": self.model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                kwargs["system"] = system
            response = self._client.messages.create(**kwargs)
            return response.content[0].text.strip()
        except Exception as exc:
            raise RuntimeError(f"Anthropic API request failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Offline Demo Mode (keeps all 3 workflow patterns genuinely running)
    # ------------------------------------------------------------------
    def _demo_response(self, prompt: str, system: str) -> str:
        marker = f"{system}\n{prompt}".lower()

        if "classify the user's software development request" in marker:
            req_match = re.search(r"user request:\s*(.+)", prompt, re.IGNORECASE | re.DOTALL)
            req_text = req_match.group(1).lower() if req_match else prompt.lower()
            if any(k in req_text for k in ("bug", "fix", "error", "crash", "broken", "exception", "fail")):
                return json.dumps(
                    {
                        "category": "Bug Fix",
                        "confidence": "High",
                        "reasoning": "The request describes resolving an unexpected error or defect in existing behavior.",
                        "recommendations": [
                            "Reproduce the issue with a minimal failing test case first.",
                            "Inspect stack traces, recent commits, and input edge cases.",
                            "Apply the smallest safe patch and add a regression test.",
                        ],
                    }
                )
            if any(k in req_text for k in ("document", "readme", "docs", "api guide", "docstring", "manual")):
                return json.dumps(
                    {
                        "category": "Documentation",
                        "confidence": "High",
                        "reasoning": "The request focuses on creating or improving technical documentation and usage guides.",
                        "recommendations": [
                            "Structure docs around audience goals (quickstart, reference, troubleshooting).",
                            "Include verified, copy-pasteable examples and configuration snippets.",
                            "Cross-link related modules and keep terminology consistent with code.",
                        ],
                    }
                )
            return json.dumps(
                {
                    "category": "New Feature",
                    "confidence": "High",
                    "reasoning": "The request describes building new application functionality and user-facing workflows.",
                    "recommendations": [
                        "Start by locking down core user stories, data schema, and API contracts.",
                        "Design authentication, authorization, and input validation early.",
                        "Deliver vertically sliced milestones with automated tests per endpoint.",
                    ],
                }
            )

        if "stage 1: request analysis" in marker:
            req_match = re.search(r"user request:\s*(.+)", prompt, re.IGNORECASE | re.DOTALL)
            user_req = req_match.group(1).strip() if req_match else "Software development task"
            return (
                "### Request Summary\n"
                f"The user wants to deliver the following capability: **{user_req}**\n\n"
                "### Target Users & Roles\n"
                "- **End Users / Staff**: Register, authenticate, and manage records securely.\n"
                "- **System Administrators**: Manage access control, audit activity, and oversee data integrity.\n\n"
                "### Key Scope & Constraints\n"
                "- Secure authentication and session lifecycle (registration, login, logout).\n"
                "- Full CRUD lifecycle for primary domain records (create, read, update, delete).\n"
                "- Strong input validation, error handling, and clean separation of concerns.\n"
                "- Keep architecture modular, maintainable, and easy to deploy for demonstration."
            )

        if "stage 2: requirements" in marker:
            return (
                "### Project Objectives\n"
                "- Provide a reliable, secure, and user-friendly system covering all requested workflows.\n"
                "- Ensure data accuracy, clear validation feedback, and maintainable code structure.\n\n"
                "### Functional Requirements\n"
                "1. **User Registration**: Allow new users to create accounts with unique email/username and strong password rules.\n"
                "2. **Authentication (Login/Logout)**: Verify credentials securely and protect record-management routes.\n"
                "3. **Add Record (Create)**: Form and API endpoint to add new student details (ID, full name, email, department, enrollment date).\n"
                "4. **View & Search Records (Read)**: List records with search/filter and detailed record view.\n"
                "5. **Update Record (Update)**: Edit existing student information with validation and confirmation.\n"
                "6. **Delete Record (Delete)**: Remove student records with explicit confirmation (prefer soft delete for audit safety).\n\n"
                "### Non-Functional Requirements\n"
                "- **Security**: Password hashing (bcrypt/Argon2), parameterized queries, CSRF/XSS protection, and auth checks on every mutation.\n"
                "- **Reliability**: Clear error states, structured logging, and automated database backups.\n"
                "- **Usability**: Clean responsive UI with accessible forms and clear inline validation messages.\n"
                "- **Performance**: Fast pagination and indexed lookup queries (<300 ms p95 for standard reads)."
            )

        if "stage 3: structured development plan" in marker:
            return (
                "## Architecture Overview\n"
                "- **Backend / API**: Python with FastAPI (or Flask) exposing REST endpoints.\n"
                "- **Database**: SQLite for local dev, PostgreSQL-ready schema with SQLAlchemy ORM.\n"
                "- **Frontend**: Clean server-rendered templates or React/Streamlit UI.\n"
                "- **Security**: Hashed passwords, JWT/session authentication, server-side validation.\n\n"
                "## Data Model\n"
                "- `users`: `id`, `full_name`, `email` (unique), `password_hash`, `role`, `created_at`\n"
                "- `students`: `id`, `student_code` (unique), `full_name`, `email`, `department`, `enrollment_date`, `created_by`, `updated_at`\n\n"
                "## Implementation Milestones\n"
                "1. **Project Setup**: Create repository structure, virtual environment, `.env`, and database configuration.\n"
                "2. **Authentication Module**: Implement `/register`, `/login`, password hashing, and auth middleware.\n"
                "3. **Student CRUD APIs**: Build `POST /students`, `GET /students`, `PUT /students/{id}`, `DELETE /students/{id}`.\n"
                "4. **User Interface**: Build registration, login, student directory, add/edit forms, and delete confirmation modal.\n"
                "5. **Validation & Testing**: Add unit/integration tests for auth and CRUD operations.\n"
                "6. **Documentation & Deployment**: Write README setup instructions, `.env.example`, and deployment notes."
            )

        if "strict software engineering evaluator" in marker:
            # First evaluation returns < 8 to clearly demonstrate Evaluator-Optimizer refinement;
            # subsequent evaluation sees the refined marker and returns >= 8 (8.9/10).
            if "refinement round 1" in marker:
                return json.dumps(
                    {
                        "score": 8.9,
                        "criteria": {
                            "accuracy": 9,
                            "completeness": 9,
                            "clarity": 9,
                            "practicality": 8.5,
                        },
                        "weaknesses": [
                            "Production monitoring and backup retention targets can be specified further during deployment."
                        ],
                        "feedback": (
                            "The plan is well-structured, addresses security and edge cases, includes explicit "
                            "acceptance criteria and test scenarios, and is ready for implementation."
                        ),
                    }
                )
            return json.dumps(
                {
                    "score": 6.8,
                    "criteria": {
                        "accuracy": 7.5,
                        "completeness": 6.0,
                        "clarity": 7.5,
                        "practicality": 6.2,
                    },
                    "weaknesses": [
                        "Missing explicit role-based authorization rules (who can edit/delete records).",
                        "No soft-delete vs. hard-delete strategy or audit trail specified for deletions.",
                        "Lacks concrete edge-case handling (duplicate emails, invalid student IDs, failed logins).",
                        "Testing section lacks specific acceptance criteria and automated test coverage goals.",
                    ],
                    "feedback": (
                        "Add RBAC permission boundaries, soft-delete/audit logging for student deletions, "
                        "input validation and duplicate-record handling, rate limiting on login, and a clear "
                        "acceptance-criteria checklist with concrete API test cases."
                    ),
                }
            )

        if "optimizer" in marker and "improve the development plan" in marker:
            plan_match = re.search(
                r"current plan:\s*(.+?)\s*(?:weaknesses identified:|evaluator feedback:)",
                prompt,
                re.IGNORECASE | re.DOTALL,
            )
            base_plan = plan_match.group(1).strip() if plan_match else ""
            return (
                f"{base_plan}\n\n"
                "## Refinements Applied (Refinement Round 1)\n"
                "### Authorization & Audit Safety\n"
                "- **RBAC Rules**: Authenticated staff can view/add/edit student records; only `admin` users can permanently purge records.\n"
                "- **Soft Delete & Audit Log**: Deleting a student sets `is_deleted = true` and `deleted_at` timestamp, recording `actor_id` in `audit_logs`.\n\n"
                "### Edge Cases & Security Hardening\n"
                "- Return `409 Conflict` with clear feedback on duplicate user emails or duplicate `student_code`.\n"
                "- Return `404 Not Found` for invalid/deleted student IDs and `422 Unprocessable Entity` for malformed fields.\n"
                "- Apply login rate limiting (e.g., 5 failed attempts / minute per IP) and generic auth error messages.\n\n"
                "### Acceptance Criteria & Automated Testing\n"
                "- [ ] Users can register, log in, and access protected routes only with a valid session/token.\n"
                "- [ ] CRUD tests verify create, duplicate-rejection, update persistence, and soft-delete visibility.\n"
                "- [ ] Unauthenticated requests to `/students/*` return `401 Unauthorized`.\n"
                "- [ ] README includes setup commands, `.env.example`, and sample API payloads.\n\n"
                "### Estimated Delivery Timeline\n"
                "- **Day 1**: Project scaffolding, DB models, migrations, and `.env` setup.\n"
                "- **Day 2**: Authentication, RBAC middleware, and login rate limiting.\n"
                "- **Day 3**: Student CRUD endpoints, soft delete, and audit logging.\n"
                "- **Day 4**: Frontend forms, validation messages, and confirmation dialogs.\n"
                "- **Day 5**: Automated tests, README documentation, and demo walkthrough."
            )

        return "Demo mode response generated."
