# Conference Attendance Pilot

Anonymous Streamlit + Gemini function-calling demonstration. All eight congress records are invented fixtures. This app contains no client workbook, real registrations, evaluation aggregates, local Codex trace or member-upload feature. The local Codex recording and real-data evaluation are separate deliverables.

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Without model credentials, Explore tools works and Live agent stays disabled.

## Server configuration

Configure both GEMINI_API_KEY and GEMINI_MODEL in Streamlit Community Cloud Secrets. Choose a function-calling model currently available to the owner's account. No model name, free tier or quota is assumed. Confirm provider settings and run the acceptance checks before describing the live agent as verified. Never paste a key into chat or commit a filled Secrets file.

Prompts and synthetic tool outputs go to Gemini. Conversation history stays in the Streamlit session's server memory and can be cleared. The app writes no conversation log to disk. Hosting and model providers may retain their own service logs under their policies. Users should keep personal/client information out of prompts.

## Deployment

Use a separate repository containing ONLY the reviewed source listed in DEPLOYMENT_MANIFEST.json. Entry point: app.py. Public app title: Conference Attendance Pilot. Published source: https://github.com/yanglin4ni/conference-attendance-pilot. Public app: https://conference-attendance-pilot.streamlit.app/. Never copy the surrounding project folder into it.

## Verification

```sh
python -m unittest discover -s tests -v
```

Automated tests use mocked Gemini responses and do not prove live access. Live acceptance: Rome/Berlin comparison, Barcelona/Lima evidence, Atlantis missing evidence, profit refusal, changed travel rate, guardrails on/off, trace download, failure states, fresh-browser and phone/QR checks.

## Live verification (30 November 2026)

The hosted Gemini agent completed six requests with nine tool calls: supported/unseen city comparison, financial-scope refusal, unknown-city handling, a changed travel rate, guards-off fallback, and guards restored. One invalid single-city compare_cities call was blocked by validation; the agent recovered with the appropriate single-city tools. A separate unsigned-in browser also completed a Barcelona/Lima request with an actual compare_cities call. The tested model was gemini-3.5-flash-lite. These checks establish demo behavior, not forecasting accuracy or guaranteed future quota/availability.

The local Codex recording remains a separate demonstration. Client-data models and outcomes are not served by this website. A real phone-camera QR check remains a final owner check.

### Current-turn language and automatic charts
The assistant chooses its response language from the current original request, including an explicit output-language instruction, while retaining history for follow-up context. The travel default is passed separately from user text. City comparisons automatically display separate bar charts for available attendance baselines and travel-cost scenarios, using actual tool outputs in input order. A metric needs at least two available values to chart; withheld values remain unavailable, never zero. These synthetic charts are not validated forecasts or city rankings.
