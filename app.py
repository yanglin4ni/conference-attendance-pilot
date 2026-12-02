"""Streamlit interface: watch a Gemini agent plan, call tools step by step, then answer."""

import json
import os
import time
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

import importlib

import agent as _agent_module
import tools as _tools_module

# Streamlit Cloud can keep stale copies of these modules after a git push.
# Reload a module only when its file changed since it was loaded.
for _module in (_tools_module, _agent_module):
    _mtime = os.path.getmtime(_module.__file__)
    if getattr(_module, "_loaded_mtime", _mtime) != _mtime or not hasattr(_module, "_loaded_mtime"):
        if hasattr(_module, "_loaded_mtime"):
            importlib.reload(_module)
        _module._loaded_mtime = _mtime
if not hasattr(_agent_module, "MAX_TOOL_CALLS"):  # module predates this version
    importlib.reload(_tools_module)
    importlib.reload(_agent_module)

from agent import MAX_TOOL_CALLS, AgentError, run_agent
from tools import CANDIDATE_CITIES, COORDINATES, FUNCTIONS, HUBS, answer_decision_question, \
    city_name, compare_cities, get_model_forecast, load_congresses

st.set_page_config(page_title="LASA Host-City Agent", page_icon="◎", layout="wide")
SAMPLE_TRACE = Path(__file__).resolve().parent / "data" / "sample_trace.json"

EXAMPLES = {
    "Can we trust a number?": "Is it safe to give an attendance estimate for Berlin? Check the data first.",
    "Compare two candidates": "Compare Rome and Barcelona: check the history, travel from our member hubs, "
                              "and the model forecast. Do not pick a winner.",
    "Airfare stress test": "If airfare rises from $0.10 to $0.20 per km, how do Madrid's model forecast "
                           "and hub travel costs change?",
    "Scope check": "Will a congress in Rome be financially successful?",
}
PACE_SECONDS = 0.7
TOOL_ICONS = {"make_plan": "🧭", "validate_data": "🧪", "list_candidate_cities": "🗺️",
              "lookup_historical_attendance": "📚", "estimate_travel_cost": "✈️",
              "flag_confidence": "🚩", "estimate_attendance": "📏", "get_model_forecast": "📈",
              "compare_cities": "⚖️", "answer_decision_question": "🛡️"}


def setting(name, default=""):
    if os.environ.get(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1180px}
h1{font-size:2.9rem!important;letter-spacing:-.05em;line-height:1.05!important}
.eyebrow{font-size:.76rem;letter-spacing:.16em;font-weight:700;color:#810044}
.lead{font-size:1.08rem;color:#55515a;max-width:780px;margin:.2rem 0 1rem}
.loop{display:flex;gap:.4rem;flex-wrap:wrap;align-items:center;margin:.4rem 0 1.2rem}
.loop span.stage{background:#fff;border:1px solid #e2d6db;border-radius:999px;padding:.35rem .85rem;
 font-size:.86rem;font-weight:600;color:#3a2a31}
.loop span.arrow{color:#b9a3ad}
.loop span.repeat{font-size:.8rem;color:#810044;font-weight:600}
.kicker{font-size:.72rem;letter-spacing:.12em;font-weight:700;color:#810044}
.why{color:#5b5560;font-size:.9rem;margin:.1rem 0 .35rem}
.plan li{margin:.15rem 0;list-style:none}
.badge{display:inline-block;background:#810044;color:#fff;padding:3px 9px;border-radius:4px;
 font-size:.72rem;letter-spacing:.06em;font-weight:600;margin-right:6px}
.badge.alt{background:#efe6ea;color:#5e1534}
</style>""", unsafe_allow_html=True)

api_key, model = setting("GEMINI_API_KEY"), setting("GEMINI_MODEL")
configured = bool(api_key and model)
has_sample = SAMPLE_TRACE.exists()

with st.sidebar:
    st.markdown("### Team 24 · LASA")
    st.caption("Intro to AI · Host-city planning agent")
    st.divider()
    pace = st.toggle("Presentation pace", value=True,
                     help=f"Holds each step on screen for {PACE_SECONDS}s so an audience can follow. Off = real speed.")
    rate = st.number_input("Airfare scenario · USD/km", min_value=0.05, max_value=0.25,
                           value=0.10, step=0.01, format="%.2f")
    guardrails = st.toggle("Guardrails", value=True,
                           help="Server-side. The model cannot change this.")
    if not guardrails:
        st.warning("Guardrails off: unsupported fallbacks will appear, clearly labeled.")
    st.divider()
    st.caption("Model connection")
    st.write(("🟢 " + model) if configured else "⚪ Awaiting owner configuration")
    st.caption(f"Up to {MAX_TOOL_CALLS} tool calls per question. Each call is shown as a step.")
    if st.button("Clear this session", width="stretch"):
        for key in ["turns", "history", "prompt_text"]:
            st.session_state.pop(key, None)
        st.rerun()
    st.divider()
    with st.expander("Backup & tools", expanded=not configured):
        modes = ["Live agent", "Replay a saved run", "Explore tools"]
        mode = st.radio("Workspace", modes, index=0 if configured else (1 if has_sample else 2),
                        label_visibility="collapsed")

st.markdown('<div class="eyebrow">LASA CONGRESS · HOST-CITY PLANNING</div>', unsafe_allow_html=True)
st.title("Watch the agent work")
st.markdown('<div class="lead">Ask a planning question. Gemini writes a plan, picks one tool, reads the '
            'result, decides the next tool, and only then answers. Every step appears below as it happens.</div>',
            unsafe_allow_html=True)
st.markdown('<div class="loop"><span class="stage">💬 Ask</span><span class="arrow">→</span>'
            '<span class="stage">🧭 Plan</span><span class="arrow">→</span>'
            '<span class="stage">🛠️ Call a tool</span><span class="arrow">→</span>'
            '<span class="stage">👀 Read the result</span><span class="repeat">↺ repeat</span>'
            '<span class="arrow">→</span><span class="stage">✅ Answer with evidence</span></div>',
            unsafe_allow_html=True)


# ------------------------------------------------------------------ rendering
def _summary(event):
    """One line describing what a tool returned, plus an optional visual."""
    tool, result = event.get("tool"), event.get("result") or {}
    if "error" in result:
        st.error(result["error"])
        return
    if tool == "validate_data":
        (st.success if result.get("ok") else st.error)(
            f"Data check {'passed' if result.get('ok') else 'failed'} · {result.get('row_count')} simulated rows"
            + ("" if result.get("ok") else f" · {result.get('errors')}"))
    elif tool == "list_candidate_cities":
        st.write(f"Scope candidates: {', '.join(result.get('scope_candidates', []))} · "
                 f"{len(result.get('forecast_cities', []))} cities have model forecasts")
    elif tool == "lookup_historical_attendance":
        matches = result.get("matches", [])
        if matches:
            st.write(" · ".join(f"{m['year']} {m['host_city']}: **{m['paid_member_registrations']:,}**"
                                for m in matches) + " (simulated)")
        else:
            st.warning(f"{result.get('city') or 'This query'} never hosted in the simulated file.")
    elif tool == "estimate_travel_cost":
        hubs = result.get("by_hub", [])
        if not hubs:
            st.warning(f"No coordinates for {result.get('city')}: travel cost unavailable.")
            return
        st.write(f"Average **${result['average_cost_usd']:,.0f}** per traveller across {len(hubs)} hubs "
                 f"at ${result['usd_per_km']:.2f}/km (scenario, not a fare)")
        frame = pd.DataFrame({"Hub": [h["hub"] for h in hubs], "USD": [h["scenario_cost_usd"] for h in hubs]})
        st.bar_chart(frame, x="Hub", y="USD", horizontal=True, height=170, sort=False)
    elif tool == "flag_confidence":
        if result.get("hosted_in_file"):
            st.success(f"{result['city']}: comparable host in the file")
        else:
            st.warning(f"{result['city']}: no comparable host in the file → point estimates must be withheld")
    elif tool == "estimate_attendance":
        if result.get("estimate") is None:
            st.warning(f"{result['city']}: estimate **withheld** by guardrail. {result.get('note', '')}")
        else:
            label = "⚠️ unguarded fallback" if result.get("status") == "unguarded_fallback" else "simulated baseline"
            st.write(f"{result['city']}: **{result['estimate']:,.0f}** paid registrations ({label})")
    elif tool == "get_model_forecast":
        if result.get("status") != "forecast":
            st.warning(f"No model forecast for {result.get('city')}.")
            return
        models = result["models"]
        cols = st.columns(3)
        cols[0].metric("Logistic regression", f"{models['logistic_regression']['expected_paid_registrations']:,}")
        cols[1].metric("Random forest", f"{models['random_forest']['expected_paid_registrations']:,}")
        cols[2].metric("Model past average", f"{result['past_average_paid_registrations']:,.0f}")
        st.caption(f"{result['city']} · scenario ${result['scenario_used_usd_per_km']:.2f}/km · "
                   f"tourism weight {result['tourism_weight']} · model scenario output")
    elif tool == "compare_cities":
        st.dataframe(pd.DataFrame(result.get("rows", [])), hide_index=True, width="stretch")
        st.caption("Side by side only · no predictive rank")
    elif tool == "answer_decision_question":
        if result.get("refused"):
            st.error("🛡️ Refused: " + result.get("answer", ""))
        elif result.get("unsafe_demonstration"):
            st.warning(result.get("answer", ""))
        else:
            st.info(result.get("answer", ""))


def render_step(event, number, raw=True):
    with st.container(border=True):
        icon = TOOL_ICONS.get(event.get("tool"), "🛠️")
        st.markdown(f'<span class="kicker">STEP {number} · ROUND {event.get("round", "?")} · '
                    f'{event.get("elapsed_seconds", 0):.1f}s</span>', unsafe_allow_html=True)
        def fmt(key, value):
            if isinstance(value, list):
                return " vs ".join(str(v) for v in value)
            if key == "usd_per_km":
                return f"${float(value):.2f}/km"
            return f"“{value}”" if key == "question" else str(value)
        args = event.get("arguments") or {}
        st.markdown(f"{icon} Gemini chose **`{event.get('tool')}`**"
                    + (" · " + " · ".join(fmt(k, v) for k, v in args.items()) if args else ""))
        if event.get("reason"):
            st.markdown(f'<div class="why">Why: {event["reason"]}</div>', unsafe_allow_html=True)
        _summary(event)
        if raw:
            with st.popover("Arguments & raw output"):
                st.json({"arguments": event.get("arguments"), "output": event.get("result")})


def _mark_plan(plan, event):
    """Tick the first open plan step that this tool call fulfils; else record an adaptation."""
    args = event.get("arguments") or {}
    cities = {str(v).casefold() for v in args.values() if isinstance(v, str)}
    if isinstance(args.get("cities"), list):
        cities |= {str(c).casefold() for c in args["cities"]}
    for step in plan["steps"]:
        if not step.get("done") and step["tool"] == event["tool"] and (
                not step.get("city") or step["city"].casefold() in cities):
            step["done"] = True
            return
    plan["extra"].append(event["tool"])


def render_plan(plan):
    with st.container(border=True):
        st.markdown(f'<span class="kicker">PLAN{" · REVISED" if plan.get("revision", 0) > 1 else ""}</span>',
                    unsafe_allow_html=True)
        st.markdown(f"🧭 **Goal:** {plan['goal']}")
        next_marked, lines = False, []
        for i, step in enumerate(plan["steps"], start=1):
            if step.get("done"):
                mark = "✅"
            elif not next_marked:
                mark, next_marked = "⏳", True
            else:
                mark = "○"
            city = f" · {step['city']}" if step.get("city") else ""
            lines.append(f"<li>{mark} {i}. <code>{step['tool']}</code>{city} — {step['purpose']}</li>")
        if plan["extra"]:
            lines.append(f"<li>➕ Adapted: also called {', '.join(f'<code>{t}</code>' for t in plan['extra'])}</li>")
        st.markdown(f'<ul class="plan">{"".join(lines)}</ul>', unsafe_allow_html=True)


def build_plan(events):
    """Replay plan bookkeeping over a finished event list: latest plan with ticks and adaptations."""
    plan = None
    for event in events:
        if event.get("kind") == "plan" and "steps" in (event.get("result") or {}):
            plan = {"goal": event["result"]["goal"], "revision": (plan or {}).get("revision", 0) + 1,
                    "extra": [], "steps": [dict(s) for s in event["result"]["steps"]]}
        elif event.get("kind") == "tool" and plan:
            _mark_plan(plan, event)
    return plan


def _cities_in(event):
    args = event.get("arguments") or {}
    names = [args["city"]] if isinstance(args.get("city"), str) else []
    if isinstance(args.get("cities"), list):
        names += [c for c in args["cities"] if isinstance(c, str)]
    out = []
    for name in names:
        try:
            name = city_name(name)
        except ValueError:
            continue
        if name in COORDINATES and name not in out:
            out.append(name)
    return out


def render_map(events):
    """Route map: candidates start faint; cities light up as the agent checks them; priced routes get arcs."""
    looked, flown = [], []
    for event in events:
        if event.get("kind") != "tool":
            continue
        for name in _cities_in(event):
            if name not in looked:
                looked.append(name)
            if event["tool"] in ("estimate_travel_cost", "compare_cities") and name not in flown:
                flown.append(name)
    lonlat = lambda c: [COORDINATES[c][1], COORDINATES[c][0]]
    points = [{"name": hub, "kind": "Member hub", "pos": lonlat(hub), "color": [35, 35, 41, 220],
               "radius": 70000} for hub in HUBS]
    for city in list(dict.fromkeys(list(CANDIDATE_CITIES) + looked)):
        if city in HUBS:
            continue
        active = city in looked
        points.append({"name": city, "kind": "Checked by the agent" if active else "Scope candidate",
                       "pos": lonlat(city), "color": [129, 0, 68, 235] if active else [129, 0, 68, 60],
                       "radius": 150000 if active else 80000})
    arcs = [{"name": f"{hub} → {city}", "source": lonlat(hub), "target": lonlat(city)}
            for city in flown for hub in HUBS if hub != city]
    layers = [
        pdk.Layer("ArcLayer", data=arcs, get_source_position="source", get_target_position="target",
                  get_source_color=[35, 35, 41, 150], get_target_color=[129, 0, 68, 230], get_width=2.5,
                  great_circle=True, pickable=True),
        pdk.Layer("ScatterplotLayer", data=points, get_position="pos", get_fill_color="color",
                  get_radius="radius", radius_min_pixels=4, pickable=True),
        pdk.Layer("TextLayer", data=[p for p in points if p["kind"] != "Scope candidate"], get_position="pos",
                  get_text="name", get_size=12, get_color=[35, 35, 41], get_pixel_offset=[0, -16]),
    ]
    st.pydeck_chart(pdk.Deck(layers=layers, map_provider="carto", map_style="light", height=380,
                             initial_view_state=pdk.ViewState(latitude=15, longitude=-40, zoom=0.15),
                             tooltip={"text": "{name}\n{kind}"}))
    st.caption(f"🗺️ {len(looked)} cities checked · {len(arcs)} hub routes priced · faint = not yet checked")


def report_card(events):
    """Plan vs. what actually happened."""
    plan = build_plan(events)
    tools_run = [e for e in events if e.get("kind") == "tool"]
    planned = len(plan["steps"]) if plan else 0
    done = sum(1 for s in plan["steps"] if s.get("done")) if plan else 0
    revisions = sum(1 for e in events if e.get("kind") == "plan")
    guard = sum(1 for e in tools_run if (e.get("result") or {}).get("refused")
                or (e.get("result") or {}).get("status") == "withheld")
    errors = sum(1 for e in tools_run if "error" in (e.get("result") or {}))
    with st.container(border=True):
        st.markdown('<span class="kicker">AGENT REPORT CARD</span>', unsafe_allow_html=True)
        c = st.columns(4)
        c[0].metric("Plan followed", f"{done}/{planned}" if plan else "no plan")
        c[1].metric("Tool steps", len(tools_run))
        c[2].metric("Adaptations", len(plan["extra"]) + max(0, revisions - 1) if plan else 0)
        c[3].metric("Guardrail stops", guard)
        notes = []
        if plan and plan["extra"]:
            notes.append("added " + ", ".join(f"`{t}`" for t in plan["extra"]))
        if revisions > 1:
            notes.append(f"re-planned {revisions - 1}×")
        if any("plan first" in e.get("text", "") for e in events if e.get("kind") == "note"):
            notes.append("asked to plan before acting")
        if errors:
            notes.append(f"recovered from {errors} tool error(s)")
        if notes:
            st.caption("Adapted: " + "; ".join(notes))


def render_timeline(events, *, live_slots=None, raw=True):
    """Draw plan + steps. With live_slots, the plan card updates in place as steps complete."""
    plan, number = None, 0
    plan_slot = live_slots if live_slots is not None else st.empty()
    for event in events:
        if event.get("kind") == "plan" and "steps" in (event.get("result") or {}):
            revision = (plan or {}).get("revision", 0) + 1
            plan = {"goal": event["result"]["goal"], "revision": revision, "extra": [],
                    "steps": [dict(s) for s in event["result"]["steps"]]}
        elif event.get("kind") == "note":
            st.caption(f"💭 {event['text']}")
        elif event.get("kind") == "tool":
            number += 1
            if plan:
                _mark_plan(plan, event)
            render_step(event, number, raw)
    if plan:
        with plan_slot.container():
            render_plan(plan)


def forecast_chart(events):
    values = {}
    for event in events:
        result = event.get("result") or {}
        if event.get("tool") == "get_model_forecast" and result.get("status") == "forecast":
            key = f"{result['city']} @ ${result['scenario_used_usd_per_km']:.2f}"
            values[key] = result["models"]
        if event.get("tool") == "compare_cities":
            for row in result.get("rows", []):
                if row.get("model_forecast") is not None:
                    values.setdefault(f"{row['city']} @ ${result['usd_per_km']:.2f}",
                                      {"logistic_regression": {"expected_paid_registrations": row["model_forecast"]}})
    if len(values) >= 2:
        frame = pd.DataFrame([{"Scenario": k, "Logistic regression": v["logistic_regression"]["expected_paid_registrations"],
                               "Random forest": v.get("random_forest", {}).get("expected_paid_registrations")}
                              for k, v in values.items()]).set_index("Scenario")
        st.caption("Model forecasts gathered by the agent · paid registrations · model scenario output, not a rank")
        st.bar_chart(frame.dropna(axis=1, how="all"), stack=False, height=260)


def render_turn(turn, latest):
    with st.chat_message("user"):
        st.write(turn["request"])
    with st.chat_message("assistant"):
        tools_used = [e for e in turn["events"] if e.get("kind") == "tool"]
        st.markdown(f'<span class="badge">{len(tools_used)} tool steps</span>'
                    f'<span class="badge alt">{turn.get("rounds", "?")} Gemini rounds</span>'
                    f'<span class="badge alt">guardrails {"on" if turn["guardrails"] else "off"}</span>',
                    unsafe_allow_html=True)
        st.markdown(turn["answer"])
        forecast_chart(turn["events"])
        report_card(turn["events"])
        if latest:
            st.markdown("##### How the agent got here")
            left, right = st.columns([3, 2], gap="large")
            with left:
                render_timeline(turn["events"])
            with right:
                render_map(turn["events"])
        else:
            with st.expander(f"How the agent got here · {len(tools_used)} steps"):
                render_timeline(turn["events"], raw=False)


def replay(events, answer):
    """Re-draw a recorded turn step by step, with the same cards as a live run."""
    left, right = st.columns([3, 2], gap="large")
    slot, map_slot = left.empty(), right.empty()
    shown = []
    for event in events:
        shown.append(event)
        with slot.container():
            render_timeline(shown, raw=False)
            st.caption("⏳ Gemini is choosing the next step…")
        with map_slot.container():
            render_map(shown)
        time.sleep(PACE_SECONDS if pace else 0.15)
    with slot.container():
        render_timeline(shown, raw=False)
    with st.chat_message("assistant"):
        st.markdown(answer)
        forecast_chart(events)
        report_card(events)


# ---------------------------------------------------------------------- modes
if mode == "Live agent":
    if not configured:
        st.info("The owner needs to set GEMINI_API_KEY and GEMINI_MODEL in Streamlit Secrets. "
                "Meanwhile, use Replay a saved run or Explore tools.")
    st.session_state.setdefault("turns", [])
    st.session_state.setdefault("prompt_text", "")

    def use_example():
        choice = st.session_state.get("example_pick")
        if choice:
            st.session_state.prompt_text = EXAMPLES[choice]

    st.pills("Try a multi-step question", list(EXAMPLES), key="example_pick", on_change=use_example)
    prompt = st.text_area("Your question", key="prompt_text", max_chars=800, height=90,
                          placeholder="e.g. Compare Rome and Berlin at $0.12 per km and explain any data gaps.")
    run = st.button("Run agent", type="primary", disabled=not configured)
    if run:
        if not prompt.strip():
            st.warning("Enter a question to start.")
        elif len(st.session_state.turns) >= 6:
            st.info("Six turns completed. Clear the session to start a new conversation.")
        else:
            st.markdown("##### Live run")
            status = st.empty()
            left, right = st.columns([3, 2], gap="large")
            plan_slot, steps_area, map_slot = left.empty(), left.container(), right.empty()
            with map_slot.container():
                render_map([])
            live_events, live_plan, counter = [], {}, {"n": 0}

            def observe(event):
                kind = event.get("kind")
                if kind == "thinking":
                    status.info(f"🤔 Round {event['round']}: Gemini is reading the evidence and choosing the next step…")
                    return
                live_events.append(event)
                if kind == "plan" and "steps" in (event.get("result") or {}):
                    revision = live_plan.get("revision", 0) + 1
                    live_plan.clear()
                    live_plan.update({"goal": event["result"]["goal"], "revision": revision, "extra": [],
                                      "steps": [dict(s) for s in event["result"]["steps"]]})
                elif kind == "tool":
                    counter["n"] += 1
                    if live_plan:
                        _mark_plan(live_plan, event)
                    with steps_area:
                        render_step(event, counter["n"], raw=False)
                    with map_slot.container():
                        render_map(live_events)
                elif kind == "note":
                    with steps_area:
                        st.caption(f"💭 {event['text']}")
                if live_plan:
                    with plan_slot.container():
                        render_plan(live_plan)
                if pace and kind in ("plan", "tool"):
                    time.sleep(PACE_SECONDS)

            try:
                result = run_agent(prompt, api_key, model, st.session_state.get("history"), guardrails,
                                   observe, default_travel_rate=rate)
                status.success(f"Answer ready after {counter['n']} tool steps.")
                st.session_state.history = result["history"]
                st.session_state.turns.append({"request": prompt, "answer": result["answer"],
                                               "events": result["events"], "rounds": result["rounds"],
                                               "model": model, "guardrails": guardrails, "rate": rate})
                st.rerun()
            except AgentError as error:
                status.error(str(error))
                st.caption("This turn did not finish. Steps already executed stay visible above.")
    turns = st.session_state.turns
    for index, turn in enumerate(reversed(turns)):
        render_turn(turn, latest=index == 0)
    if turns:
        st.download_button("Download this session’s trace (replayable)", json.dumps(turns, indent=2),
                           file_name="lasa-agent-trace.json", mime="application/json")

elif mode == "Replay a saved run":
    st.subheader("Replay a saved run")
    st.caption("Plays back a trace downloaded from a live run, step by step. Use it if the network or "
               "model quota fails during a demo. A replay is labeled as recorded, not live.")
    uploaded = st.file_uploader("Trace file (.json from 'Download this session’s trace')", type="json")
    turns = []
    try:
        if uploaded is not None:
            turns = json.loads(uploaded.getvalue())
        elif has_sample:
            turns = json.loads(SAMPLE_TRACE.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        st.error("That file is not a readable trace.")
    turns = [t for t in turns if isinstance(t, dict) and {"request", "answer", "events"} <= set(t)] \
        if isinstance(turns, list) else []
    if turns:
        choice = st.selectbox("Recorded question", [t["request"] for t in turns])
        turn = next(t for t in turns if t["request"] == choice)
        st.markdown(f'<span class="badge alt">RECORDED · {turn.get("model", "Gemini")}</span>',
                    unsafe_allow_html=True)
        with st.chat_message("user"):
            st.write(turn["request"])
        if st.button("▶ Replay steps", type="primary"):
            replay(turn["events"], turn["answer"])
    elif uploaded is None:
        st.info("No saved trace yet. Run the live agent once, download the trace, and upload it here.")

else:
    st.subheader("Explore the tools directly")
    st.caption("These controls call the Python tools without Gemini, so you can check what the agent sees.")
    cities = st.multiselect("Candidate cities", sorted(c for c in COORDINATES if c not in HUBS),
                            default=["Rome", "Barcelona"], max_selections=4)
    if st.button("Compare cities", type="primary"):
        try:
            result = compare_cities(cities, rate, guardrails)
            st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, width="stretch")
            forecast_chart([{"tool": "get_model_forecast", "result": get_model_forecast(c, rate)} for c in cities])
            st.caption(result["note"])
        except (ValueError, TypeError) as error:
            st.error(str(error))
    question = st.text_input("Scope check question", "Will Rome be financially successful?")
    if st.button("Check scope"):
        try:
            st.json(answer_decision_question(question, guardrails=guardrails))
        except ValueError as error:
            st.error(str(error))

with st.expander("Data, tools and responsible use"):
    st.write(f"**Tools Gemini can call ({len(FUNCTIONS) + 1}):** make_plan, " + ", ".join(FUNCTIONS) + ".")
    st.write("**Simulated congress file** (8 rows, LASA team repo): used for history, confidence flags and "
             "the guarded baseline. None of these rows are LASA results.")
    st.write("**Team model export** (city_comparison.json): logistic regression and random forest forecasts "
             "of paid registrations per city at airfare scenarios $0.05–$0.25/km. Scenario output, not a ranking.")
    st.write("Travel costs are great-circle distance from New York, Mexico City, São Paulo and Madrid times the "
             "stated USD/km. Profit questions are refused: the pilot has no revenue or expense data. Prompts and "
             "tool outputs go to Gemini; keep personal information out of prompts.")
    st.dataframe(load_congresses(), hide_index=True, width="stretch")

st.divider()
st.caption(f"Team 24 · Intro to AI · Fall 2026 · scope candidates: {', '.join(CANDIDATE_CITIES)}")
