import unittest
from pathlib import Path
from unittest.mock import patch, Mock
import requests
from streamlit.testing.v1 import AppTest
from agent import AgentError, call_gemini, execute_tool, run_agent
from tools import compare_cities, estimate_attendance, estimate_travel_cost


class ToolTests(unittest.TestCase):
    def test_supported_baseline(self):
        self.assertEqual(estimate_attendance('Barcelona')['estimate'], 3000)

    def test_unknown_guardrail(self):
        self.assertIsNone(estimate_attendance('Atlantis')['estimate'])
        self.assertEqual(estimate_attendance('Atlantis', False)['estimate'], 2762.5)
        self.assertIsNone(estimate_travel_cost('Atlantis')['scenario_cost_usd'])

    def test_rate_and_duplicates(self):
        low = estimate_travel_cost('Rome', .1)['scenario_cost_usd']
        high = estimate_travel_cost('Rome', .2)['scenario_cost_usd']
        self.assertAlmostEqual(high, low * 2, delta=.02)
        for cities in [['Rome'], ['Rome', 'rome']]:
            with self.assertRaises(ValueError):
                compare_cities(cities)

    def test_agent_cannot_override_server_guardrails(self):
        self.assertIn('error', execute_tool('estimate_attendance', {'city': 'Rome', 'guardrails': False}, True))
        self.assertIn('error', execute_tool('shell', {}, True))

    def test_financial_scope(self):
        result = execute_tool('answer_decision_question', {'question': 'Can Rome be financially successful?'}, True)
        self.assertTrue(result['refused'])


class AgentTests(unittest.TestCase):
    def test_actual_tool_execution_and_signature_preservation(self):
        calls = []
        def fake(key, model, contents):
            calls.append(list(contents))
            if len(calls) == 1:
                return {'role': 'model', 'parts': [{'thoughtSignature': 'fixture-signature', 'functionCall': {'name': 'compare_cities', 'args': {'cities': ['Rome', 'Berlin']}}}]}
            self.assertEqual(contents[1]['parts'][0]['thoughtSignature'], 'fixture-signature')
            self.assertIsNone(contents[2]['parts'][0]['functionResponse']['response']['predictive_rank'])
            return {'role': 'model', 'parts': [{'text': 'Synthetic fixture: estimates withheld.'}]}
        result = run_agent('Compare Rome and Berlin', 'test-only', 'gemini-test', request_fn=fake)
        self.assertEqual(result['events'][0]['tool'], 'compare_cities')
        self.assertEqual(len(result['history']), 4)

    def test_missing_key(self):
        with self.assertRaises(AgentError):
            run_agent('Compare cities', '', 'gemini-test')

    def test_quota_and_timeout(self):
        with patch('agent.requests.post', return_value=Mock(ok=False, status_code=429)):
            with self.assertRaisesRegex(AgentError, 'quota'):
                call_gemini('test-only', 'gemini-test', [])
        with patch('agent.requests.post', side_effect=requests.Timeout()):
            with self.assertRaisesRegex(AgentError, 'timed out'):
                call_gemini('test-only', 'gemini-test', [])


class InterfaceTests(unittest.TestCase):
    def test_manual_comparison_and_scope(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=15).run()
        self.assertEqual(len(app.exception), 0)
        next(b for b in app.button if b.label == 'Compare cities').click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.dataframe), 2)
        next(b for b in app.button if b.label == 'Check scope').click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any('Revenue and expense evidence' in item.value for item in app.json))

    def test_live_agent_disabled_without_key(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=15).run()
        app.radio[0].set_value('Live agent').run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(next(b for b in app.button if b.label == 'Run agent').disabled)


if __name__ == '__main__':
    unittest.main()
