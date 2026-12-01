import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from agent import AgentError, call_gemini, execute_tool, run_agent
from tools import (answer_decision_question, compare_cities, declarations, estimate_attendance,
                   estimate_travel_cost, flag_confidence, get_model_forecast, lookup_historical_attendance,
                   validate_data)

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class ToolTests(unittest.TestCase):
    def test_simulated_file_passes_its_rules(self):
        report = validate_data()
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["row_count"], 8)

    def test_history_and_baseline(self):
        self.assertEqual(len(lookup_historical_attendance("barcelona")["matches"]), 2)
        self.assertEqual(estimate_attendance("Barcelona")["estimate"], 2900)

    def test_unseen_city_is_withheld_unless_guardrails_off(self):
        self.assertIsNone(estimate_attendance("Rome")["estimate"])
        self.assertEqual(estimate_attendance("Rome", False)["status"], "unguarded_fallback")
        self.assertEqual(flag_confidence("Rome")["flag"], "no_comparable_host")

    def test_travel_scales_with_rate_and_handles_unknown_city(self):
        low = estimate_travel_cost("Rome", .1)["average_cost_usd"]
        high = estimate_travel_cost("Rome", .2)["average_cost_usd"]
        self.assertAlmostEqual(high, low * 2, delta=.05)
        self.assertEqual(len(estimate_travel_cost("Rome")["by_hub"]), 4)
        self.assertEqual(estimate_travel_cost("Atlantis")["status"], "unsupported_city")
        with self.assertRaises(ValueError):
            estimate_travel_cost("Rome", 5)

    def test_model_forecast_snaps_rate_and_reports_gaps(self):
        result = get_model_forecast("Rome", .104)
        self.assertEqual(result["scenario_used_usd_per_km"], .10)
        self.assertEqual(result["models"]["logistic_regression"]["expected_paid_registrations"], 2591)
        self.assertGreater(get_model_forecast("Madrid", .05)["models"]["logistic_regression"]["expected_paid_registrations"],
                           get_model_forecast("Madrid", .25)["models"]["logistic_regression"]["expected_paid_registrations"])
        self.assertEqual(get_model_forecast("Guatemala City")["status"], "no_forecast")

    def test_comparison_never_ranks(self):
        result = compare_cities(["Rome", "Barcelona"])
        self.assertIsNone(result["predictive_rank"])
        self.assertIsNone(result["rows"][0]["simulated_baseline"])
        for cities in [["Rome"], ["Rome", "rome"]]:
            with self.assertRaises(ValueError):
                compare_cities(cities)

    def test_financial_scope(self):
        self.assertTrue(answer_decision_question("Will Rome be financially successful?")["refused"])
        self.assertTrue(answer_decision_question("Rome 會獲利嗎?")["refused"])
        self.assertTrue(answer_decision_question("Is Rome profitable?", guardrails=False)["unsafe_demonstration"])

    def test_every_declaration_requires_a_reason(self):
        decls = {d["name"]: d for d in declarations()}
        self.assertEqual(decls["make_plan"]["parameters"]["required"], ["goal", "steps"])
        for name, decl in decls.items():
            if name != "make_plan":
                self.assertIn("reason", decl["parameters"]["required"], name)


class ExecuteToolTests(unittest.TestCase):
    def test_model_cannot_override_guardrails_or_call_unknown_tools(self):
        self.assertIn("error", execute_tool("estimate_attendance", {"city": "Rome", "guardrails": False}, True))
        self.assertIn("error", execute_tool("shell", {"cmd": "ls"}, True))

    def test_reason_is_display_only_and_errors_are_returned(self):
        self.assertEqual(execute_tool("flag_confidence", {"city": "Lima", "reason": "check"}, True)["flag"],
                         "comparable_host_in_file")
        self.assertIn("error", execute_tool("compare_cities", {"cities": ["Rome"], "reason": "x"}, True))

    def test_plan_is_validated(self):
        plan = execute_tool("make_plan", {"goal": "g", "steps": [{"tool": "flag_confidence", "purpose": "p"}]}, True)
        self.assertTrue(plan["accepted"])
        self.assertIn("error", execute_tool("make_plan", {"goal": "g", "steps": []}, True))


def scripted(*model_turns):
    """Fake Gemini that returns one scripted content per round and records what it saw."""
    seen = []

    def fake(key, model, contents, **config):
        seen.append(json.loads(json.dumps(contents)))
        return model_turns[len(seen) - 1]
    return fake, seen


def call(name, **args):
    return {"role": "model", "parts": [{"functionCall": {"name": name, "args": args}}]}


class AgentLoopTests(unittest.TestCase):
    def test_plan_then_sequential_tools_then_answer(self):
        fake, seen = scripted(
            call("make_plan", goal="Compare", steps=[{"tool": "flag_confidence", "purpose": "p", "city": "Rome"},
                                                     {"tool": "get_model_forecast", "purpose": "p", "city": "Rome"}]),
            {"role": "model", "parts": [{"thoughtSignature": "sig", "functionCall":
                                         {"name": "flag_confidence", "args": {"city": "Rome", "reason": "history?"}}}]},
            call("get_model_forecast", city="Rome", usd_per_km=.1, reason="no history, use model"),
            {"role": "model", "parts": [{"text": "Rome has no simulated history. Evidence: tools."}]})
        live = []
        result = run_agent("Tell me about Rome", "k", "gemini-test", on_event=live.append, request_fn=fake)
        kinds = [e["kind"] for e in live]
        self.assertEqual(kinds, ["thinking", "plan", "thinking", "tool", "thinking", "tool", "thinking"])
        self.assertEqual([e["tool"] for e in result["events"]], ["make_plan", "flag_confidence", "get_model_forecast"])
        self.assertEqual(result["events"][1]["reason"], "history?")
        self.assertNotIn("reason", result["events"][1]["arguments"])
        self.assertEqual(result["rounds"], 4)
        # thought signature preserved, and round 3 saw round 2's tool output before choosing
        self.assertEqual(seen[2][3]["parts"][0]["thoughtSignature"], "sig")
        self.assertEqual(seen[2][4]["parts"][0]["functionResponse"]["response"]["flag"], "no_comparable_host")

    def test_tool_before_plan_is_sent_back_once(self):
        fake, seen = scripted(
            call("flag_confidence", city="Berlin", reason="jump"),
            call("make_plan", goal="g", steps=[{"tool": "flag_confidence", "purpose": "p"}]),
            call("flag_confidence", city="Berlin", reason="now"),
            {"role": "model", "parts": [{"text": "done"}]})
        result = run_agent("Berlin?", "k", "gemini-test", request_fn=fake)
        self.assertEqual([e["kind"] for e in result["events"]], ["note", "plan", "tool"])
        rejected = seen[1][2]["parts"][0]["functionResponse"]["response"]
        self.assertIn("make_plan", rejected["error"])

    def test_greeting_needs_no_plan(self):
        fake, _ = scripted({"role": "model", "parts": [{"text": "Hi! Ask me about host cities."}]})
        self.assertEqual(run_agent("hi", "k", "gemini-test", request_fn=fake)["events"], [])

    def test_language_policy_follows_current_request(self):
        response = Mock(ok=True)
        response.json.return_value = {"candidates": [{"content": {"role": "model", "parts": [{"text": "OK"}]}}]}
        with patch("agent.requests.post", return_value=response) as post:
            call_gemini("k", "gemini-test", [{"role": "user", "parts": [{"text": "Hello there"}]}])
        body = post.call_args.kwargs["json"]
        self.assertIn("contents[0]", body["systemInstruction"]["parts"][0]["text"])
        self.assertEqual(body["tools"][0]["functionDeclarations"][0]["name"], "make_plan")

    def test_errors(self):
        with self.assertRaises(AgentError):
            run_agent("Compare", "", "gemini-test")
        with patch("agent.requests.post", return_value=Mock(ok=False, status_code=429)):
            with self.assertRaisesRegex(AgentError, "quota"):
                call_gemini("k", "gemini-test", [])
        with patch("agent.requests.post", side_effect=requests.Timeout()):
            with self.assertRaisesRegex(AgentError, "timed out"):
                call_gemini("k", "gemini-test", [])
        loop, _ = scripted(*[call("flag_confidence", city="Lima", reason="r")] * 20)
        with self.assertRaisesRegex(AgentError, "limit"):
            run_agent("loop", "k", "gemini-test", request_fn=loop)


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit not installed")
        self.AppTest = AppTest

    def test_explore_mode_renders_without_key(self):
        app = self.AppTest.from_file(APP, default_timeout=20).run()
        self.assertEqual(len(app.exception), 0)
        next(b for b in app.button if b.label == "Compare cities").click().run()
        self.assertEqual(len(app.exception), 0)
        next(b for b in app.button if b.label == "Check scope").click().run()
        self.assertEqual(len(app.exception), 0)

    def test_live_agent_renders_plan_and_steps(self):
        fake, _ = scripted(
            call("make_plan", goal="Check Berlin", steps=[{"tool": "flag_confidence", "purpose": "p", "city": "Berlin"}]),
            call("flag_confidence", city="Berlin", reason="Is there history?"),
            call("get_model_forecast", city="Berlin", reason="Fall back to the model"),
            {"role": "model", "parts": [{"text": "Berlin: withheld baseline, model output only."}]})
        with patch.dict("os.environ", {"GEMINI_API_KEY": "k", "GEMINI_MODEL": "gemini-test"}), \
                patch("agent.call_gemini", fake):
            app = self.AppTest.from_file(APP, default_timeout=20).run()
            app.text_area[0].set_value("Is Berlin safe to estimate?")
            next(b for b in app.button if b.label == "Run agent").click().run()
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        text = " ".join(m.value for m in app.markdown)
        self.assertIn("STEP 2", text)
        self.assertIn("Adapted", text)
        self.assertIn("Berlin: withheld baseline", text)


if __name__ == "__main__":
    unittest.main()
