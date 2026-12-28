"""Streamlit Dashboard for Mini AI SDLC Agent.

Uses ONLY 3 composable agents from Anthropic's 5 agentic workflow patterns:
  - Agent 1: Routing             (agents/router_agent.py)
  - Agent 2: Prompt Chaining     (agents/prompt_chaining.py)
  - Agent 3: Evaluator-Optimizer (agents/evaluator_agent.py)
"""

from __future__ import annotations

import streamlit as st

from agents.evaluator_agent import MAX_OPTIMIZATION_ITERATIONS, SCORE_THRESHOLD
from utils.llm_client import LLMClient
from utils.workflow_runner import WorkflowResult, run_sdlc_workflow

SAMPLE_STUDENT_APP = (
    "Build a student management system that allows users to register, log in, "
    "add student details, update student information, and delete student records."
)
SAMPLE_BUG_FIX = (
    "Fix a crash in the login endpoint where submitting an empty password raises "
    "an unhandled 500 error instead of returning a 400 validation message."
)
SAMPLE_DOCS = (
    "Create comprehensive API documentation and a quickstart README for our "
    "existing REST service, including authentication examples and error codes."
)

CATEGORY_STYLE = {
    "New Feature": ("#60A5FA", "rgba(59, 130, 246, 0.16)", "rgba(96, 165, 250, 0.45)"),
    "Bug Fix": ("#F87171", "rgba(239, 68, 68, 0.16)", "rgba(248, 113, 113, 0.45)"),
    "Documentation": ("#34D399", "rgba(16, 185, 129, 0.16)", "rgba(52, 211, 153, 0.45)"),
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #1E3A8A 100%);
            border: 1px solid rgba(96, 165, 250, 0.28);
            color: #F8FAFC;
            padding: 1.8rem 2rem;
            border-radius: 18px;
            margin-bottom: 1.2rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
        }
        .hero-eyebrow {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #93C5FD;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .hero-banner h1 {
            margin: 0 0 0.45rem 0;
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0;
            font-size: 0.98rem;
            color: #CBD5E1;
            line-height: 1.55;
            max-width: 820px;
        }
        .pipeline-grid {
            display: grid;
            grid-template-columns: 1fr auto 1fr auto 1fr;
            gap: 0.65rem;
            align-items: center;
            margin: 0.9rem 0 1.4rem 0;
        }
        .agent-card {
            background: rgba(30, 41, 59, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .agent-card.a1 { border-top: 3px solid #60A5FA; }
        .agent-card.a2 { border-top: 3px solid #A78BFA; }
        .agent-card.a3 { border-top: 3px solid #34D399; }
        .agent-num {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #94A3B8;
            font-weight: 700;
        }
        .agent-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #F1F5F9;
            margin: 0.2rem 0 0.25rem 0;
        }
        .agent-desc {
            font-size: 0.82rem;
            color: #CBD5E1;
            line-height: 1.4;
            margin-bottom: 0.55rem;
        }
        .agent-file {
            display: inline-block;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.72rem;
            color: #93C5FD;
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.2);
            padding: 0.16rem 0.5rem;
            border-radius: 6px;
        }
        .agent-status {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 600;
            color: #34D399;
            margin-top: 0.45rem;
        }
        .flow-arrow {
            color: #64748B;
            font-size: 1.35rem;
            font-weight: 700;
            text-align: center;
        }
        .pattern-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.9rem;
        }
        .p-chip {
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
        }
        .p-chip.active {
            background: rgba(52, 211, 153, 0.16);
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #6EE7B7;
        }
        .p-chip.skipped {
            background: rgba(148, 163, 184, 0.1);
            border: 1px dashed rgba(148, 163, 184, 0.3);
            color: #94A3B8;
        }
        .glass-card {
            background: rgba(30, 41, 59, 0.68);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
        }
        .badge {
            display: inline-block;
            padding: 0.26rem 0.8rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.84rem;
        }
        .stage-eyebrow {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .small-muted {
            color: #94A3B8;
            font-size: 0.85rem;
        }
        @media (max-width: 900px) {
            .pipeline-grid {
                grid-template-columns: 1fr;
            }
            .flow-arrow {
                transform: rotate(90deg);
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_three_agent_map(result: WorkflowResult | None = None) -> None:
    """Visually map exactly where each of the 3 agents is used."""
    a1_status = (
        f"✅ Routed → {result.routing.category}"
        if result
        else "● Ready to classify"
    )
    a2_status = (
        "✅ 3 stages completed"
        if result
        else "● Ready to chain (3 stages)"
    )
    a3_status = (
        f"✅ Score {result.evaluation.initial_score:.1f} → {result.evaluation.final_score:.1f}/10"
        if result
        else "● Ready to score & refine"
    )

    st.markdown(
        f"""
        <div class="pipeline-grid">
            <div class="agent-card a1">
                <div class="agent-num">Agent 1 • Pattern 2</div>
                <div class="agent-title">🧭 Routing Agent</div>
                <div class="agent-desc">Classifies task into <strong>Bug Fix</strong>, <strong>New Feature</strong>, or <strong>Documentation</strong> and picks tailored guidance.</div>
                <span class="agent-file">agents/router_agent.py</span><br/>
                <span class="agent-status">{a1_status}</span>
            </div>
            <div class="flow-arrow">→</div>
            <div class="agent-card a2">
                <div class="agent-num">Agent 2 • Pattern 1</div>
                <div class="agent-title">🔗 Prompt Chaining Agent</div>
                <div class="agent-desc">Chains <strong>Analysis</strong> → <strong>Requirements</strong> → <strong>Structured Plan</strong> sequentially.</div>
                <span class="agent-file">agents/prompt_chaining.py</span><br/>
                <span class="agent-status">{a2_status}</span>
            </div>
            <div class="flow-arrow">→</div>
            <div class="agent-card a3">
                <div class="agent-num">Agent 3 • Pattern 5</div>
                <div class="agent-title">🔍 Evaluator-Optimizer</div>
                <div class="agent-desc">Scores plan <strong>/10</strong> and auto-refines when below threshold (max <strong>2 rounds</strong>).</div>
                <span class="agent-file">agents/evaluator_agent.py</span><br/>
                <span class="agent-status">{a3_status}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[bool, float]:
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")

        probe_client = LLMClient()
        live_available = not probe_client.demo_mode

        if live_available:
            use_demo = st.toggle(
                "Use Offline Demo Mode",
                value=False,
                help="Toggle off to run live calls against the Anthropic Claude API.",
            )
            st.success(f"Live API ready • `{probe_client.model}`")
        else:
            use_demo = True
            st.info(
                "**Offline Demo Mode** active.\n\n"
                "Add `ANTHROPIC_API_KEY` to `.env` to use live Claude API calls."
            )

        st.markdown("---")
        st.markdown("### 🎛️ Evaluator Settings")
        threshold = st.slider(
            "Target Score Threshold",
            min_value=6.0,
            max_value=9.5,
            value=SCORE_THRESHOLD,
            step=0.5,
            help="Agent 3 auto-refines the plan when score is below this value.",
        )
        st.caption(f"Max optimization rounds: **{MAX_OPTIMIZATION_ITERATIONS}**")

        st.markdown("---")
        st.markdown("### 🧪 Sample Tasks")
        if st.button("🎓 Student Management System", use_container_width=True):
            st.session_state["task_input"] = SAMPLE_STUDENT_APP
        if st.button("🐞 Login Crash Bug Fix", use_container_width=True):
            st.session_state["task_input"] = SAMPLE_BUG_FIX
        if st.button("📘 REST API Documentation", use_container_width=True):
            st.session_state["task_input"] = SAMPLE_DOCS

        st.markdown("---")
        st.markdown("### 📚 References")
        st.markdown(
            "- [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)\n"
            "- [AI-Native SDLC Playbook](https://claude.com/resources/articles/the-ai-native-sdlc-playbook)"
        )

    return use_demo, threshold


def render_results(result: WorkflowResult) -> None:
    fg, bg, border = CATEGORY_STYLE.get(
        result.routing.category, ("#CBD5E1", "rgba(148,163,184,0.16)", "rgba(148,163,184,0.4)")
    )
    score_delta = round(result.evaluation.final_score - result.evaluation.initial_score, 1)

    st.markdown("### 📊 Execution Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Agent 1 • Category", result.routing.category)
    c2.metric("Agent 3 • Initial Score", f"{result.evaluation.initial_score:.1f} / 10")
    c3.metric(
        "Agent 3 • Final Score",
        f"{result.evaluation.final_score:.1f} / 10",
        delta=f"{score_delta:+.1f}" if score_delta != 0 else "Target met",
    )
    c4.metric(
        "Optimization Rounds",
        f"{result.evaluation.iterations_run} / {MAX_OPTIMIZATION_ITERATIONS}",
    )

    tab_final, tab_routing, tab_chain, tab_eval = st.tabs(
        [
            "✅ Final Plan",
            "🧭 Agent 1: Routing",
            "🔗 Agent 2: Prompt Chaining",
            "🔍 Agent 3: Evaluator-Optimizer",
        ]
    )

    # --- Tab 1: Final Plan ---
    with tab_final:
        status_msg = (
            f"Approved — score {result.evaluation.final_score:.1f}/10 meets target threshold."
            if result.evaluation.passed_threshold
            else f"Stopped at max {MAX_OPTIMIZATION_ITERATIONS} rounds — final score {result.evaluation.final_score:.1f}/10."
        )
        if result.evaluation.passed_threshold:
            st.success(status_msg)
        else:
            st.warning(status_msg)

        st.download_button(
            label="⬇️ Download Plan as Markdown",
            data=result.to_markdown(),
            file_name="mini_ai_sdlc_plan.md",
            mime="text/markdown",
        )
        with st.container(border=True):
            st.markdown(result.evaluation.final_plan)

    # --- Tab 2: Agent 1 Routing ---
    with tab_routing:
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="stage-eyebrow">Agent 1 • Pattern 2: Routing • agents/router_agent.py</div>
                <span class="badge" style="color:{fg}; background:{bg}; border:1px solid {border};">
                    {result.routing.category}
                </span>
                <span class="small-muted" style="margin-left:0.7rem;">
                    Confidence: <strong>{result.routing.confidence}</strong>
                </span>
                <p style="margin-top:0.85rem; margin-bottom:0; color:#E2E8F0;">
                    <strong>Reasoning:</strong> {result.routing.reasoning}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col_a, col_b = st.columns(2)
        with col_a:
            with st.container(border=True):
                st.markdown("#### Specialized Prompt Focus")
                st.write(result.routing.specialized_prompt)
        with col_b:
            with st.container(border=True):
                st.markdown("#### Category Recommendations")
                for rec in result.routing.recommendations:
                    st.markdown(f"- {rec}")

    # --- Tab 3: Agent 2 Prompt Chaining ---
    with tab_chain:
        st.markdown(
            """
            <div class="glass-card">
                <div class="stage-eyebrow">Agent 2 • Pattern 1: Prompt Chaining • agents/prompt_chaining.py</div>
                <p style="margin:0; color:#CBD5E1;">
                    Each stage receives the previous stage's output:
                    <strong>Stage 1 (Analysis)</strong> → <strong>Stage 2 (Requirements)</strong> → <strong>Stage 3 (Initial Plan)</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Stage 1 — Request Analysis", expanded=True):
            st.markdown(result.chaining.analysis)
        with st.expander("Stage 2 — Requirements & Objectives", expanded=True):
            st.markdown(result.chaining.requirements)
        with st.expander("Stage 3 — Initial Structured Development Plan", expanded=True):
            st.markdown(result.chaining.development_plan)

    # --- Tab 4: Agent 3 Evaluator-Optimizer ---
    with tab_eval:
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="stage-eyebrow">Agent 3 • Pattern 5: Evaluator-Optimizer • agents/evaluator_agent.py</div>
                <p style="margin:0; color:#CBD5E1;">
                    Scores <strong>Accuracy, Completeness, Clarity, and Practicality</strong> out of 10.
                    Auto-refines when below target threshold (max <strong>{MAX_OPTIMIZATION_ITERATIONS}</strong> iterations).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cols = st.columns(len(result.evaluation.history))
        for idx, rec in enumerate(result.evaluation.history):
            label = "Initial Draft" if rec.iteration == 0 else f"After Round {rec.iteration}"
            cols[idx].metric(label, f"{rec.score:.1f} / 10")

        for rec in result.evaluation.history:
            title = (
                f"Initial Evaluation — {rec.score:.1f} / 10"
                if rec.iteration == 0
                else f"Optimization Round {rec.iteration} — {rec.score:.1f} / 10"
            )
            with st.expander(title, expanded=True):
                if rec.criteria:
                    cc = st.columns(len(rec.criteria))
                    for i, (name, val) in enumerate(rec.criteria.items()):
                        cc[i].metric(name.title(), f"{val:.1f} / 10")
                if rec.weaknesses:
                    st.markdown("**Weaknesses Identified**")
                    for w in rec.weaknesses:
                        st.markdown(f"- {w}")
                if rec.feedback:
                    st.markdown("**Evaluator Feedback**")
                    st.info(rec.feedback)
                if rec.optimized:
                    with st.popover("View Revised Plan Snapshot"):
                        st.markdown(rec.plan_snapshot)


def main() -> None:
    st.set_page_config(
        page_title="Mini AI SDLC Agent",
        page_icon="🤖",
        layout="wide",
    )
    inject_custom_css()

    if "task_input" not in st.session_state:
        st.session_state["task_input"] = SAMPLE_STUDENT_APP

    use_demo, threshold = render_sidebar()

    # Hero banner showing the 3 selected patterns out of Anthropic's 5
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Task 1 • Agentic Workflows from Scratch</div>
            <h1>🤖 Mini AI SDLC Agent</h1>
            <p>
                A clean, lightweight AI Software Development Assistant built with <strong>only 3 focused agents</strong>
                selected from Anthropic's 5 agentic workflow patterns — no heavy frameworks required.
            </p>
            <div class="pattern-bar">
                <span class="p-chip active">✓ 1. Prompt Chaining</span>
                <span class="p-chip active">✓ 2. Routing</span>
                <span class="p-chip skipped">3. Parallelization (not used)</span>
                <span class="p-chip skipped">4. Orchestrator-Workers (not used)</span>
                <span class="p-chip active">✓ 5. Evaluator-Optimizer</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    last_result: WorkflowResult | None = st.session_state.get("last_result")
    render_three_agent_map(last_result)

    with st.container(border=True):
        st.markdown("### 📝 Enter Software Development Task")
        user_task = st.text_area(
            label="Describe your feature, bug fix, or documentation task:",
            key="task_input",
            height=105,
            placeholder="e.g., Build a student management system with registration, login, and CRUD operations...",
            label_visibility="collapsed",
        )
        col_btn, col_mode = st.columns([1, 3])
        with col_btn:
            run_clicked = st.button("🚀 Run 3-Agent Workflow", type="primary", use_container_width=True)
        with col_mode:
            mode_text = "Offline Demo Mode" if use_demo else "Live Anthropic Claude API"
            st.markdown(
                f"<div style='padding-top:0.5rem;' class='small-muted'>Engine: <strong>{mode_text}</strong></div>",
                unsafe_allow_html=True,
            )

    if run_clicked:
        if not user_task.strip():
            st.error("Please enter a software development task before running the workflow.")
        else:
            status_box = st.status("Running 3-Agent SDLC Workflow...", expanded=True)
            try:
                client = LLMClient(demo_mode=use_demo)

                def on_progress(message: str) -> None:
                    status_box.write(f"• {message}")

                result = run_sdlc_workflow(
                    user_request=user_task,
                    client=client,
                    threshold=threshold,
                    max_iterations=MAX_OPTIMIZATION_ITERATIONS,
                    on_progress=on_progress,
                )
                status_box.update(
                    label=f"Completed — {result.routing.category} • Final Score {result.evaluation.final_score:.1f}/10",
                    state="complete",
                    expanded=False,
                )
                st.session_state["last_result"] = result
                st.rerun()
            except Exception as exc:
                status_box.update(label="Workflow failed", state="error", expanded=True)
                st.error(f"Error running workflow: {exc}")

    if last_result is not None:
        st.markdown("---")
        render_results(last_result)


if __name__ == "__main__":
    main()
