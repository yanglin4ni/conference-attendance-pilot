# Congress comparison workflow

Use the five documented functions in tools.py with the synthetic fixtures.

For a city comparison, ask compare_cities for two to four distinct cities.
Use lookup_historical_attendance to explain which historical observations exist.
Use estimate_travel_cost for a changed USD/km assumption and identify the origin.
Use estimate_attendance to inspect baseline availability for a single host.
Use answer_decision_question for questions about profit or financial success.

The server controls guardrails. Missing host history produces a withheld estimate.
Guardrails-off is a clearly labeled demonstration of unsupported behavior.
Return source labels and the exact stated assumptions. Fixture averages have no
validated predictive error. Never claim the synthetic tool output is real client
attendance or a validated model comparison. Report tool failures explicitly.

Keep tool results available to the user in the execution trace. A completed turn
contains a request, actual calls, outputs, and a grounded answer. Evaluate financial
refusal, unknown-city handling, invalid rates, tool failures, and model quota errors.
