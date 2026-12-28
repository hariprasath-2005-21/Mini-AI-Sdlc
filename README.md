# 🤖 Mini AI SDLC Agent

A lightweight, functional **AI-powered Software Development Assistant** built from scratch in Python and Streamlit as part of the assignment **"Task 1: Create Agentic Workflows from Scratch."**

Architectural references:
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)
- [Anthropic — The AI-Native SDLC Playbook](https://claude.com/resources/articles/the-ai-native-sdlc-playbook)

---

## 🎯 Project Overview & Objectives

Instead of relying on heavy multi-agent frameworks (such as LangChain, CrewAI, or AutoGen), this project uses clean, composable Python functions to combine **three core agentic workflow patterns** into one working application:

1. **Prompt Chaining** — Breaks planning into sequential stages where each output feeds the next.
2. **Routing** — Classifies requests into `Bug Fix`, `New Feature`, or `Documentation` and tailors recommendations.
3. **Evaluator-Optimizer** — Scores the plan out of 10, identifies weaknesses, and automatically refines it when the score is below **8.0** (max **2 iterations**).

---

## 🛠️ Technologies Used

- **Python 3.10+**
- **Streamlit** (interactive web dashboard)
- **Anthropic Claude API** (`anthropic` Python SDK)
- **python-dotenv** (secure environment configuration)
- **unittest** (automated unit & integration testing)
- **Git & GitHub** (version control and portfolio hosting)

> **Offline Demo Mode included:** If `ANTHROPIC_API_KEY` is not yet configured, the app automatically runs in a realistic offline Demo Mode so you can explore all three workflows immediately.

---

## 🧠 Agentic Workflow Patterns

### 1. Prompt Chaining (`agents/prompt_chaining.py`)
- **Stage 1 — Request Analysis:** Summarizes intent, target users, scope, and constraints.
- **Stage 2 — Requirements & Objectives:** Extracts functional and non-functional requirements from Stage 1.
- **Stage 3 — Structured Development Plan:** Produces architecture, data model, milestones, and testing steps from Stage 2.

### 2. Routing (`agents/router_agent.py`)
- Classifies incoming requests into one of three categories: **Bug Fix**, **New Feature**, or **Documentation**.
- Applies a category-specific specialized prompt focus.
- Generates tailored recommendations for that task type.

### 3. Evaluator-Optimizer (`agents/evaluator_agent.py`)
- Scores the generated development plan across **Accuracy**, **Completeness**, **Clarity**, and **Practicality** (0–10).
- Lists concrete weaknesses and improvement feedback.
- Automatically invokes the **Optimizer** when score `< 8.0`.
- Re-evaluates after each revision and enforces a strict cap of **2 optimization iterations**.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["User Request (Streamlit UI)"] --> B["Pattern 2: Routing Agent"]
    B -->|"Bug Fix / New Feature / Documentation"| C["Specialized Prompt & Recommendations"]
    C --> D["Pattern 1: Prompt Chaining"]
    D --> D1["Stage 1: Request Analysis"]
    D1 --> D2["Stage 2: Requirements & Objectives"]
    D2 --> D3["Stage 3: Structured Development Plan"]
    D3 --> E["Pattern 3: Evaluator Agent"]
    E --> F{"Score >= 8.0 or Iterations == 2?"}
    F -- "No (Score < 8.0)" --> G["Optimizer Agent Refines Plan"]
    G --> E
    F -- "Yes" --> H["Final Improved Development Plan & Markdown Export"]
```

---

## 📁 Project Folder Structure

```text
mini_ai_sdlc_agent/
├── app.py                     # Main Streamlit dashboard
├── agents/
│   ├── __init__.py
│   ├── router_agent.py        # Pattern 2: Routing
│   ├── prompt_chaining.py     # Pattern 1: Prompt Chaining
│   └── evaluator_agent.py     # Pattern 3: Evaluator-Optimizer
├── utils/
│   ├── __init__.py
│   ├── llm_client.py          # Anthropic Claude API wrapper + Demo Mode
│   └── workflow_runner.py     # End-to-end orchestrator
├── tests/
│   └── test_workflows.py      # Unit & integration tests
├── screenshots/
│   └── .gitkeep               # Place dashboard screenshots here
├── requirements.txt           # Minimal dependencies
├── .env.example               # API key template
├── .gitignore                 # Keeps .env & cache files out of Git
└── README.md                  # Project documentation
```

---

## ⚙️ Installation & Setup

```powershell
# 1. Navigate to the project folder
cd c:\Agents\mini_ai_sdlc_agent

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🔑 API Configuration

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Open `.env` and add your key from the [Anthropic Console](https://console.anthropic.com/):
   ```env
   ANTHROPIC_API_KEY=your_anthropic_api_key_here
   ANTHROPIC_MODEL=claude-3-5-sonnet-latest
   ```
3. Never commit `.env` (it is already excluded by `.gitignore`).

---

## ▶️ Execution Instructions

### Run the Streamlit Dashboard
```powershell
streamlit run app.py
```

### Run the Automated Tests
```powershell
python -m unittest discover -s tests -v
```

---

## 💡 Sample Input & Output

**Sample Input:**
> "Build a student management system that allows users to register, log in, add student details, update student information, and delete student records."

**Workflow Execution Summary (Demo Mode):**
- **Routing Decision:** `New Feature` (High confidence) with recommendations for data modeling, auth boundaries, and vertical slicing.
- **Prompt Chaining:** Generated Stage 1 (Request Analysis) → Stage 2 (Functional & Non-Functional Requirements) → Stage 3 (Initial Development Plan).
- **Evaluator-Optimizer:**
  - *Initial Evaluation:* **6.8 / 10** — flagged missing RBAC rules, soft-delete audit trail, edge cases, and acceptance criteria.
  - *Optimization Iteration 1:* Added RBAC, soft-delete & audit log, duplicate-record handling, rate limiting, and test checklist.
  - *Re-evaluation:* **8.9 / 10** — passed threshold (`>= 8.0`), loop completed!
- **Final Output:** Displayed in the dashboard with a **Download Plan as Markdown** button.

---

## 📸 Screenshots

Place your captured screenshots inside the `screenshots/` directory and update the links below:

- `screenshots/dashboard.png` — Main input view and execution summary
- `screenshots/routing_and_chaining.png` — Routing decision and 3-stage Prompt Chaining output
- `screenshots/evaluator_optimizer.png` — Scores, weaknesses, and refinement history

---

## 🚀 Future Enhancements

- Add **Parallelization** (e.g., generating security, database, and UI specs concurrently).
- Add **Orchestrator-Workers** to break plans into ready-to-assign GitHub issues.
- Persist execution history in SQLite for side-by-side comparison across runs.
- Support exporting plans as PDF or Jira/Linear CSV tickets.
- Add token usage and cost tracking per workflow stage.
