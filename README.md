# LASA Host-City Agent (Conference Attendance Pilot)

Team 24 · Intro to AI · Fall 2026. Public app: https://conference-attendance-pilot.streamlit.app/

A Streamlit page where a Gemini agent works in visible steps:

1. **Ask**: the user asks a planning question.
2. **Plan**: Gemini calls `make_plan`; the page shows the plan as a checklist.
3. **Act**: Gemini calls one tool, with a one-line *reason*. The app runs it and shows the result as a step card (chart, metric or warning).
4. **Observe and repeat**: Gemini reads the result and picks the next tool. The checklist ticks; unplanned calls appear as "Adapted".
5. **Answer**: a grounded answer ending with the evidence used, plus a chart of the forecasts gathered and an **agent report card** (plan followed x/y, tool steps, adaptations, guardrail stops).

While it runs, a **route map** sits beside the steps: scope candidates start faint, each city lights up when the agent checks it, and priced routes draw arcs from the four member hubs.

If Gemini calls a tool before planning, the app sends that call back unexecuted and asks for a plan first (once per question). Greetings need no plan. **Presentation pace** (sidebar, on by default) holds each step for 0.7 s so an audience can follow; turn it off for real speed. Replay and Explore tools live under **Backup & tools** in the sidebar.

## Tools (tools.py)

Built from the team repo https://github.com/ywang0408/LASA.

| Tool | Source | What it does |
| --- | --- | --- |
| `make_plan` | agent.py | Records the plan the UI renders |
| `validate_data` | simulated file | Checks the 8-row fixture against its rules |
| `list_candidate_cities` | both | Scope candidates, forecast cities, hubs |
| `lookup_historical_attendance` | simulated file | Past paid registrations by city/year |
| `estimate_travel_cost` | coordinates | Distance from New York, Mexico City, São Paulo, Madrid × USD/km |
| `flag_confidence` | simulated file | Flags a city with no comparable host |
| `estimate_attendance` | simulated file | Baseline; withheld for unseen hosts while guardrails are on |
| `get_model_forecast` | `data/city_comparison.json` | Team logistic-regression and random-forest forecasts at $0.05–$0.25/km |
| `compare_cities` | all | Side-by-side table, no predictive rank |
| `answer_decision_question` | — | Refuses profit / financial-success questions while guardrails are on |

Guardrails are server-side; the model cannot change them. Loop limits: 14 Gemini rounds, 16 tool calls, 100 s per question.

## Data

- `data/simulated_congresses.csv` is synthetic (see `data/SIMULATION.md`). It is not LASA's history.
- `data/city_comparison.json` is the team's published city-level model export. It holds aggregate forecasts only, no member records. It is scenario output, not a validated ranking.

## Run and test

```sh
python -m pip install -r requirements.txt
streamlit run app.py
python -m unittest discover -s tests -v
```

Configure `GEMINI_API_KEY` and `GEMINI_MODEL` (a function-calling model, e.g. the one tested before) in Streamlit Secrets. Without them, Replay and Explore tools still work.

## Demo-day fallback

After a good live run, click **Download this session’s trace** and commit it as `data/sample_trace.json`. **Replay a saved run** then plays it back step by step, labeled RECORDED, if the network or quota fails.

Prompts and tool outputs go to Gemini. Keep personal information out of prompts.
