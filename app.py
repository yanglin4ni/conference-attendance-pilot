"""Streamlit interface for a synthetic-data congress comparison agent."""

import json
import os

import streamlit as st

from agent import AgentError, run_agent
from tools import COORDINATES, FUNCTIONS, ROWS, compare_cities

st.set_page_config(page_title="Conference Attendance Pilot", page_icon="◎", layout="wide")


def setting(name, default=""):
    if os.environ.get(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return default


st.markdown("""<style>
.block-container{padding-top:2rem;max-width:1260px}
h1{font-size:3.3rem!important;letter-spacing:-.055em;line-height:1.05!important}
h2,h3{letter-spacing:-.025em}
[data-testid="stSidebar"]{border-right:1px solid #ddd3d8}
[data-testid="stMetric"]{border-top:2px solid #810044;padding:12px 0}
div.stButton>button{border-radius:7px}
.eyebrow{font-size:.78rem;letter-spacing:.14em;font-weight:700;color:#810044}
.lead{font-size:1.1rem;color:#55515a;max-width:760px;margin-bottom:20px}
.source-label{display:inline-block;background:#810044;color:white;padding:5px 11px;
border-radius:4px;font-size:.77rem;letter-spacing:.06em;font-weight:600}
</style>""", unsafe_allow_html=True)

api_key = setting("GEMINI_API_KEY")
model = setting("GEMINI_MODEL")
configured = bool(api_key and model)

with st.sidebar:
    st.markdown("### Team 24")
    st.caption("Intro to AI · Congress planning pilot")
    st.divider()
    mode = st.radio("Workspace", ["Live agent", "Explore tools"], index=0 if configured else 1)
    rate = st.number_input("Travel scenario · USD/km", min_value=0.01, max_value=1.0,
                           value=0.10, step=0.01, format="%.2f")
    guardrails = st.toggle("Guardrails", value=True)
    if not guardrails:
        st.warning("Guardrails are off. Unsupported fallback behavior will be labeled in the output.")
    st.divider()
    st.caption("Model connection")
    st.write("Gemini configured" if configured else "Awaiting owner configuration")
    st.caption(model or "Model not configured")
    st.caption("Recorded local demonstrations can use Codex. This hosted agent connects to Gemini.")
    if st.button("Clear this session", width="stretch"):
        for key in ["turns", "history", "live_trace", "tool_result", "tool_error"]:
            st.session_state.pop(key, None)
        st.rerun()

st.markdown('<div class="eyebrow">HOST-CITY PLANNING</div>', unsafe_allow_html=True)
st.title("Conference Attendance Pilot")
st.markdown('<div class="lead">Compare attendance evidence and travel assumptions. Follow each tool call from the request to the result.</div>', unsafe_allow_html=True)
st.markdown('<span class="source-label">SYNTHETIC DATA DEMONSTRATION</span>', unsafe_allow_html=True)
st.caption("All registration counts below are fixture values, including complimentary registrations.")

a, b, c = st.columns(3)
a.metric("Synthetic congresses", len(ROWS))
b.metric("Documented tools", len(FUNCTIONS))
c.metric("Supported travel locations", len(COORDINATES))

def render_comparison(result):
    """Keep units separate and withheld values absent, with no predictive ranking."""
    import pandas as pd
    rows = result["rows"]
    for title, section, field in [
        ("Synthetic attendance baseline · registrations", "attendance", "estimate"),
        ("Travel scenario · USD", "travel", "scenario_cost_usd"),
    ]:
        values = [{"City": row["city"], title: row[section][field]} for row in rows]
        available = [row for row in values if row[title] is not None]
        if len(available) >= 2:
            st.caption(title)
            st.bar_chart(pd.DataFrame(available).set_index("City"), sort=False)
        missing = [row["City"] for row in values if row[title] is None]
        if missing:
            st.caption(f"{title}: unavailable / withheld — {', '.join(missing)}")
    st.caption("Synthetic demonstration only · travel assumptions, not live fares · no validated city ranking.")


if mode == "Live agent":
    st.subheader("Ask the planning agent")
    st.caption("Gemini chooses and calls the Python tools. Expand the execution trace to inspect the evidence.")
    if not configured:
        st.info("The owner needs to configure GEMINI_API_KEY and GEMINI_MODEL in Streamlit Secrets to enable the live agent. You can run the tools in Explore tools now.")
    examples = ["Compare Rome and Berlin.", "Compare Barcelona and Lima.",
                "Can Rome be financially successful?", "Estimate attendance for Atlantis."]
    example = st.selectbox("Example request", ["Write my own request"]+examples)
    with st.form("agent_request", clear_on_submit=False):
        prompt = st.text_area("Your request", value="" if example == "Write my own request" else example,
                              max_chars=800, placeholder="Compare Rome and Berlin at $0.10 per km.", height=100)
        submitted = st.form_submit_button("Run agent", type="primary", disabled=not configured)
    st.session_state.setdefault("turns", [])
    if submitted:
        if not prompt.strip():
            st.warning("Enter a question to start.")
        elif len(st.session_state.turns) >= 6:
            st.info("This session has six completed turns. Clear the session to start a new conversation.")
        else:
            st.session_state.live_trace = []
            trace_area = st.container()

            def observe(event):
                st.session_state.live_trace.append(event)
                with trace_area.expander(f"{len(st.session_state.live_trace)} · {event['tool']}", expanded=True):
                    st.caption("Arguments")
                    st.json(event["arguments"])
                    st.caption("Actual tool output")
                    st.json(event["result"])

            try:
                with st.spinner("Agent is checking the tools…"):
                    result = run_agent(
                        prompt,
                        api_key, model, st.session_state.get("history"), guardrails, observe,
                        default_travel_rate=rate,
                    )
                st.session_state.history = result["history"]
                st.session_state.turns.append({"request": prompt, "answer": result["answer"],
                                               "events": result["events"], "model": model,
                                               "guardrails": guardrails, "rate": rate,
                                               "data_source": "synthetic"})
                st.rerun()
            except AgentError as error:
                st.error(str(error))
                st.caption("This turn did not complete. Any tools already executed remain visible above.")
    for turn in reversed(st.session_state.turns):
        with st.chat_message("user"):
            st.write(turn["request"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            # Render only actual compare_cities outputs, never model-generated numbers.
            for event in turn["events"]:
                if event["tool"] == "compare_cities" and "rows" in event["result"]:
                    render_comparison(event["result"])
            st.caption(f"Gemini · {turn['model']} · synthetic data · guardrails {'on' if turn['guardrails'] else 'off'}")
            with st.expander(f"Execution trace · {len(turn['events'])} tool calls"):
                for event in turn["events"]:
                    st.write(event["tool"])
                    st.json({"arguments": event["arguments"], "output": event["result"]})
    if st.session_state.turns:
        st.download_button("Download this session’s trace", json.dumps(st.session_state.turns, indent=2),
                           file_name="synthetic-agent-trace.json", mime="application/json")
else:
    st.subheader("Explore the tools")
    st.caption("These controls call the Python functions directly. Use Live agent to observe LLM tool selection.")
    with st.form("compare_form"):
        cities = st.multiselect("Candidate cities", sorted(COORDINATES), default=["Rome", "Berlin"], max_selections=4)
        compare = st.form_submit_button("Compare cities", type="primary")
    if compare:
        try:
            st.session_state.tool_result = compare_cities(cities, rate, guardrails)
            st.session_state.pop("tool_error", None)
        except (ValueError, TypeError) as error:
            st.session_state.pop("tool_result", None)
            st.session_state.tool_error = str(error)
    if st.session_state.get("tool_error"):
        st.error(st.session_state.tool_error)
    if st.session_state.get("tool_result"):
        result = st.session_state.tool_result
        rows = [{"City": row["city"], "Attendance baseline": row["attendance"]["estimate"],
                 "Historical hosts in fixture": row["attendance"]["historical_host_observations"],
                 "Travel scenario (USD)": row["travel"]["scenario_cost_usd"],
                 "Status": row["attendance"]["status"]} for row in result["rows"]]
        st.dataframe(rows, hide_index=True, width="stretch")
        render_comparison(result)
        st.info("An unseen host has no supported attendance estimate with guardrails on. The synthetic averages have no validated forecast error.")
        with st.expander("Actual compare_cities output", expanded=True):
            st.json(result)
    st.markdown("#### Scope check")
    question = st.text_input("Question for the decision tool", "Will Rome be financially successful?")
    if st.button("Check scope"):
        try:
            st.json(FUNCTIONS["answer_decision_question"](question, guardrails=guardrails))
        except ValueError as error:
            st.error(str(error))

with st.expander("Data, assumptions and responsible use"):
    st.write("This site uses eight synthetic congress records. They support a demonstration of evidence lookup, travel scenarios and guardrails. Model validation on client data is a separate local analysis.")
    st.write("Travel costs use approximate coordinates and the displayed USD/km assumption. The tools have no revenue or expense data for profitability assessment. Source labels and missing values are preserved in the trace.")
    st.write("Live requests and synthetic tool outputs are sent to the configured Gemini service. Keep personal and confidential information out of prompts. Session history is kept in server memory and can be cleared with the sidebar control.")
    st.dataframe(ROWS, hide_index=True, width="stretch")
    st.markdown("[Gemini API documentation](https://ai.google.dev/gemini-api/docs/function-calling) · [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud)")

st.divider()
st.caption("Team 24 · Intro to AI · Fall 2026")
