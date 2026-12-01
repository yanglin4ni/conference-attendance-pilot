# LASA host-city agent workflow

Use for questions comparing candidate LASA congress host cities.

1. Call `make_plan` first with the intended tool steps.
2. Call `validate_data` or `flag_confidence` before quoting a historical number.
3. Use `lookup_historical_attendance` and `estimate_attendance` for the simulated baseline. A withheld estimate stays withheld.
4. Use `get_model_forecast` for the team model output at the stated airfare scenario.
5. Use `estimate_travel_cost` with an explicit USD/km rate. It is a scenario, not a fare.
6. Use `compare_cities` for a side-by-side table. Never name a winner or rank.
7. Send profit, revenue or financial-success questions to `answer_decision_question` and respect a refusal.

One tool per step, each with a reason. Adapt the plan when a result shows a data gap. End with the evidence used.
