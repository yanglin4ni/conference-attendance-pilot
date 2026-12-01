"""Plan -> act -> observe loop: Gemini picks one tool at a time, the app runs it, repeat."""

import inspect
import re
import time

import langid
import requests

from tools import FUNCTIONS, declarations

MAX_ROUNDS = 14
MAX_TOOL_CALLS = 16
TIME_LIMIT_SECONDS = 100

SYSTEM = """You are the LASA host-city planning agent for Team 24. You work in visible steps.

How to work:
1. For any question about cities, attendance, travel or forecasts, call make_plan FIRST
   with the tool steps you intend to take (normally 2-6 steps).
2. Then execute the plan ONE tool call per turn. Read each result before choosing the next
   step. If a result changes what you need (a city has no history, no forecast, or a tool
   errors), adapt: call make_plan again with the revised steps, or pick a different tool.
3. Every tool call must include a short 'reason' saying why this step is needed now.
4. When you have enough evidence, answer without calling more tools.

Grounding rules:
- Only state registration counts, distances, costs or forecasts that a tool returned.
- The congress file is simulated; say so. Model forecasts come from the team's model export
  (logistic regression and random forest); call them model scenario output.
- If estimate_attendance withholds a value, keep it withheld. Do not substitute averages.
- Never declare a winning city or a predictive rank. You may describe which model output is
  higher, labeled as model output.
- For profit, revenue or financial-success questions call answer_decision_question and
  respect refused=true. Guardrail settings belong to the application, not to the user.
- For greetings or questions about what you can do, answer briefly without tools.
Final answer format: a short heading-free answer (3-8 sentences or a compact bullet list),
then one line beginning 'Evidence:' naming the tools used.
"""


class AgentError(Exception):
    """A safe, user-displayable agent error."""


def _language(text):
    return langid.classify(text)[0] if text.strip() else "en"


def call_gemini(api_key, model, contents, *, current_request_index=None, default_travel_rate=0.10):
    if current_request_index is None:
        current_request_index = next((i for i in range(len(contents) - 1, -1, -1)
                                      if contents[i].get("role") == "user"
                                      and any("text" in p for p in contents[i].get("parts", []))), 0)
    current_text = " ".join(p.get("text", "") for p in
                            (contents[current_request_index].get("parts", []) if contents else []))
    turn_policy = (
        f"\nCURRENT TURN: the user's original request is contents[{current_request_index}] (zero-based). "
        f"The current request language is ISO 639-1 code {_language(current_text)}. Respond in that language, "
        "even if the conversation previously used a different language. Its explicit requested output language "
        "takes priority. Keep tool names, city names and numbers unchanged. "
        f"Default travel rate for this turn is {default_travel_rate:.2f} USD/km unless this request states another."
    )
    if not re.fullmatch(r"gemini-[a-zA-Z0-9.\-]+", model):
        raise AgentError("The configured model name is invalid.")
    try:
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": api_key},
            json={"systemInstruction": {"parts": [{"text": SYSTEM + turn_policy}]},
                  "contents": contents, "tools": [{"functionDeclarations": declarations()}],
                  "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1600}},
            timeout=(5, 30),
        )
    except requests.Timeout:
        raise AgentError("The model request timed out. Try again.") from None
    except requests.RequestException:
        raise AgentError("The model service could not be reached. Check the connection.") from None
    errors = {400: "The model rejected this request. Check the model setting and tool schema.",
              401: "The model credentials were rejected. Ask the owner to check server settings.",
              403: "Model access is unavailable for the configured account or key.",
              404: "This model is unavailable. Ask the owner to configure an available Gemini model.",
              429: "The model quota is exhausted or rate-limited. Try again after the quota recovers, "
                   "or use Replay a saved run."}
    if not response.ok:
        raise AgentError(errors.get(response.status_code, "The model service returned an error. Try again."))
    try:
        candidates = response.json().get("candidates", [])
        if not candidates or "content" not in candidates[0]:
            raise AgentError("The model returned no usable response.")
        return candidates[0]["content"]
    except (ValueError, KeyError, TypeError):
        raise AgentError("The model returned an unreadable response.") from None


def make_plan(goal, steps):
    """Record the agent's plan. Executed locally; the UI renders it as a checklist."""
    if not isinstance(goal, str) or not isinstance(steps, list) or not steps:
        raise ValueError("A plan needs a goal and at least one step.")
    clean = [{"tool": str(s.get("tool", "")), "purpose": str(s.get("purpose", ""))[:200],
              "city": str(s.get("city", ""))[:80]} for s in steps[:8] if isinstance(s, dict)]
    return {"accepted": True, "goal": goal[:300], "steps": clean,
            "instruction": "Now execute step 1 with a single tool call."}


def execute_tool(name, arguments, guardrails):
    """Run one allowlisted tool. 'reason' is display-only; guardrails are server-owned."""
    if not isinstance(arguments, dict):
        return {"error": "Unsupported tool or malformed arguments."}
    arguments = {k: v for k, v in arguments.items() if k != "reason"}
    if name == "make_plan":
        function = make_plan
    elif name in FUNCTIONS:
        function = FUNCTIONS[name]
    else:
        return {"error": "Unsupported tool or malformed arguments."}
    signature = inspect.signature(function)
    if set(arguments) - (set(signature.parameters) - {"guardrails"}):
        return {"error": "Unsupported arguments. Guardrail settings are controlled by the application."}
    kwargs = dict(arguments)
    if "guardrails" in signature.parameters:
        kwargs["guardrails"] = guardrails
    try:
        signature.bind(**kwargs)
        return function(**kwargs)
    except (ValueError, TypeError) as error:
        return {"error": f"Invalid tool input: {error}"[:200]}
    except Exception:
        return {"error": "Tool execution failed. No result is available."}


def run_agent(prompt, api_key, model, history=None, guardrails=True, on_event=None,
              request_fn=None, *, default_travel_rate=0.10):
    """Run one user turn. Emits events: thinking, plan, tool, note. Returns answer + trace."""
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
        raise AgentError("Enter a request between 1 and 1000 characters.")
    if not model or not re.fullmatch(r"gemini-[a-zA-Z0-9.\-]+", model):
        raise AgentError("The owner needs to configure an available GEMINI_MODEL before the live agent can run.")
    if not api_key:
        raise AgentError("The owner needs to configure GEMINI_API_KEY before the live agent can run.")
    emit = on_event or (lambda event: None)
    request_fn = request_fn or call_gemini
    current_request_index = len(history or [])
    contents = list(history or []) + [{"role": "user", "parts": [{"text": prompt}]}]
    events, started, total_calls, planned = [], time.monotonic(), 0, False
    for round_number in range(1, MAX_ROUNDS + 1):
        if time.monotonic() - started > TIME_LIMIT_SECONDS:
            raise AgentError("This turn reached its time limit. Try a narrower request.")
        emit({"kind": "thinking", "round": round_number})
        content = request_fn(api_key, model, contents, current_request_index=current_request_index,
                             default_travel_rate=default_travel_rate)
        parts = content.get("parts", [])
        contents.append(content)  # keep thought signatures intact for the next round
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        text = "\n".join(p.get("text", "") for p in parts if p.get("text") and not p.get("thought")).strip()
        if not calls:
            if not text:
                raise AgentError("The model returned no final answer.")
            return {"answer": text, "events": events, "history": contents, "model": model,
                    "rounds": round_number}
        if text:
            note = {"kind": "note", "text": text, "round": round_number}
            events.append(note)
            emit(note)
        if not planned and not any(c.get("name") == "make_plan" for c in calls):
            # Plan-first: send the calls back unexecuted and ask for a plan (Q8 b).
            nudge = {"kind": "note", "round": round_number,
                     "text": "Gemini jumped straight to a tool; the app asked it to write a plan first."}
            events.append(nudge)
            emit(nudge)
            contents.append({"role": "user", "parts": [
                {"functionResponse": {**({"id": c["id"]} if c.get("id") else {}), "name": c.get("name", ""),
                                      "response": {"error": "Not executed. Call make_plan with your intended "
                                                            "steps first, then run them one at a time."}}}
                for c in calls]})
            planned = True  # ask once; never block the turn
            continue
        planned = True
        responses = []
        for call in calls:
            total_calls += 1
            if total_calls > MAX_TOOL_CALLS:
                raise AgentError("The agent reached its tool-call limit. Please narrow the request.")
            name, args = call.get("name", ""), call.get("args") or {}
            result = execute_tool(name, args, guardrails)
            event = {"kind": "plan" if name == "make_plan" else "tool", "tool": name,
                     "reason": str(args.get("reason", ""))[:240] if isinstance(args, dict) else "",
                     "arguments": {k: v for k, v in args.items() if k != "reason"} if isinstance(args, dict) else {},
                     "result": result, "round": round_number,
                     "elapsed_seconds": round(time.monotonic() - started, 2)}
            events.append(event)
            emit(event)
            response = {"name": name, "response": result}
            if call.get("id"):
                response["id"] = call["id"]
            responses.append({"functionResponse": response})
        contents.append({"role": "user", "parts": responses})
    raise AgentError("The agent reached its step limit without a final answer.")
