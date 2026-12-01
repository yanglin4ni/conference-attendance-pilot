"""Agent tools for the LASA host-city pilot (Team 24).

Every public function in FUNCTIONS is a tool Gemini may call. Docstrings are the
contract the model reads. Two data sources are bundled:

* data/simulated_congresses.csv: eight simulated congresses (LASA team repo).
* data/city_comparison.json: the team's city-level model export (logistic
  regression and random forest, scored at airfare scenarios 0.05-0.25 USD/km).

The server controls guardrails. The model cannot switch them off.
"""

from __future__ import annotations

import csv
import json
import math
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONGRESS_PATH = ROOT / "data" / "simulated_congresses.csv"
FORECAST_PATH = ROOT / "data" / "city_comparison.json"

REQUIRED_COLUMNS = ("year", "host_city", "host_country", "paid_member_registrations",
                    "usa_registrations", "latam_and_other_registrations", "data_source")
HUBS = ("New York", "Mexico City", "Sao Paulo", "Madrid")
CANDIDATE_CITIES = ("Barcelona", "Buenos Aires", "Rome", "Berlin", "Guatemala City")
PAID_MIN, PAID_MAX = 1900, 3400

_BASE_COORDINATES = {
    "Barcelona": (41.39, 2.17), "Buenos Aires": (-34.60, -58.38), "Rome": (41.90, 12.50),
    "Berlin": (52.52, 13.40), "Guatemala City": (14.63, -90.51), "Boston": (42.36, -71.06),
    "Lima": (-12.05, -77.04), "Guadalajara": (20.66, -103.35), "Montreal": (45.50, -73.57),
    "New York": (40.71, -74.01), "Mexico City": (19.43, -99.13), "Sao Paulo": (-23.55, -46.63),
    "Madrid": (40.42, -3.70), "Vancouver": (49.28, -123.12), "Bogota": (4.71, -74.07),
    "San Francisco": (37.77, -122.42), "Paris": (48.86, 2.35),
}
TOOL_NAMES = ("lookup_historical_attendance", "estimate_travel_cost", "flag_confidence",
              "estimate_attendance", "get_model_forecast", "compare_cities",
              "answer_decision_question", "list_candidate_cities", "validate_data")


# ---------------------------------------------------------------- data access
@lru_cache(maxsize=1)
def _forecasts() -> dict:
    return json.loads(FORECAST_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _coordinates() -> dict:
    coords = dict(_BASE_COORDINATES)
    for name, city in _forecasts()["cities"].items():
        coords.setdefault(name, (city["latitude"], city["longitude"]))
    return coords


COORDINATES = _coordinates()
_ALIASES = {"são paulo": "Sao Paulo", "bogotá": "Bogota", "nyc": "New York",
            "new york city": "New York", "ciudad de méxico": "Mexico City", "roma": "Rome",
            "montréal": "Montreal", "berlín": "Berlin", "barcelone": "Barcelona"}


def city_name(value) -> str:
    """Validate a city argument and return its canonical spelling when known."""
    if not isinstance(value, str) or not value.strip() or len(value) > 80:
        raise ValueError("Enter a city name between 1 and 80 characters.")
    normalized = " ".join(value.split())
    folded = normalized.casefold()
    if folded in _ALIASES:
        return _ALIASES[folded]
    return next((city for city in COORDINATES if city.casefold() == folded), normalized)


def _rate(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Travel rate must be numeric.")
    rate = float(value)
    if not math.isfinite(rate) or not 0 < rate <= 1:
        raise ValueError("Travel rate must be greater than 0 and at most 1 USD/km.")
    return rate


@lru_cache(maxsize=1)
def _rows() -> tuple:
    with CONGRESS_PATH.open(newline="", encoding="utf-8") as handle:
        return tuple({"year": int(r["year"]), "host_city": r["host_city"],
                      "host_country": r["host_country"],
                      "paid_member_registrations": int(r["paid_member_registrations"]),
                      "usa_registrations": int(r["usa_registrations"]),
                      "latam_and_other_registrations": int(r["latam_and_other_registrations"]),
                      "data_source": r["data_source"]} for r in csv.DictReader(handle))


def load_congresses() -> list[dict]:
    return [dict(row) for row in _rows()]


def _haversine(origin: str, destination: str) -> float:
    lat1, lon1 = COORDINATES[origin]
    lat2, lon2 = COORDINATES[destination]
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return round(2 * 6371.0 * math.asin(math.sqrt(min(1.0, a))), 1)


# ---------------------------------------------------------------------- tools
def validate_data() -> dict:
    """Check the simulated congress file against its written rules before quoting numbers.

    Returns:
        ok (bool), errors (list), row_count, data_source. Stop and report if ok is false.
    """
    errors = []
    with CONGRESS_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            errors.append(f"missing columns: {', '.join(missing)}")
        rows = list(reader)
    for line, row in enumerate(rows, start=2):
        if any(not (row.get(c) or "").strip() for c in REQUIRED_COLUMNS):
            errors.append(f"line {line}: blank field")
            continue
        if row["data_source"] != "simulated":
            errors.append(f"line {line}: data_source must be 'simulated'")
        paid, usa, other = (int(row[c]) for c in ("paid_member_registrations", "usa_registrations",
                                                  "latam_and_other_registrations"))
        if usa + other != paid:
            errors.append(f"line {line}: origin segments do not add up")
        if not PAID_MIN <= paid <= PAID_MAX:
            errors.append(f"line {line}: paid registrations outside {PAID_MIN}-{PAID_MAX}")
    return {"ok": not errors, "errors": errors, "row_count": len(rows), "data_source": "simulated"}


def list_candidate_cities() -> dict:
    """List the cities the tools know about, so a plan can pick valid candidates.

    Returns:
        scope_candidates (the five cities named in the project scope), forecast_cities
        (cities with a model forecast), historical_hosts (cities in the simulated file),
        member_hubs (travel origins), and supported_travel_destinations.
    """
    return {"scope_candidates": list(CANDIDATE_CITIES),
            "forecast_cities": sorted(_forecasts()["cities"]),
            "historical_hosts": sorted({r["host_city"] for r in _rows()}),
            "member_hubs": list(HUBS),
            "supported_travel_destinations": sorted(c for c in COORDINATES if c not in HUBS)}


def lookup_historical_attendance(city: str | None = None, year: int | None = None) -> dict:
    """Retrieve simulated paid registrations for past congresses, by host city and/or year.

    Args:
        city: Host city, case-insensitive. Optional.
        year: Congress year. Optional. Omit both to list every row.
    Returns:
        matches (rows with USA and Latin America & Others segments), note, data_source.
        An empty list means the city never hosted in this file.
    """
    target = city_name(city) if city else None
    matches = [dict(r) for r in _rows()
               if (target is None or r["host_city"].casefold() == target.casefold())
               and (year is None or r["year"] == int(year))]
    return {"city": target, "year": year, "matches": matches, "data_source": "simulated",
            "note": f"{len(matches)} simulated row(s) matched. Counts are fixture values, not LASA records."}


def estimate_travel_cost(city: str, usd_per_km: float = 0.10) -> dict:
    """Scenario travel cost from the four member hubs: great-circle distance x USD/km.

    Args:
        city: Destination city.
        usd_per_km: Airfare planning scenario, >0 and <=1. Not a live fare.
    Returns:
        by_hub (hub, distance_km, scenario_cost_usd), average_cost_usd, status.
        status 'unsupported_city' means no coordinates, so no cost.
    """
    city, rate = city_name(city), _rate(usd_per_km)
    base = {"city": city, "usd_per_km": rate, "hubs": list(HUBS),
            "note": "Distance times the stated USD/km scenario. Not a live airfare quote."}
    if city not in COORDINATES:
        return {**base, "by_hub": [], "average_cost_usd": None, "status": "unsupported_city"}
    by_hub = [{"hub": hub, "distance_km": _haversine(hub, city),
               "scenario_cost_usd": round(_haversine(hub, city) * rate, 2)} for hub in HUBS]
    average = round(sum(item["scenario_cost_usd"] for item in by_hub) / len(by_hub), 2)
    return {**base, "by_hub": by_hub, "average_cost_usd": average, "status": "scenario"}


def flag_confidence(city: str) -> dict:
    """Flag whether a city has a comparable host row in the simulated file.

    Returns:
        hosted_in_file, flag ('comparable_host_in_file' or 'no_comparable_host'),
        historical_hosts, and has_model_forecast.
    """
    city = city_name(city)
    hosts = sorted({r["host_city"] for r in _rows()})
    hosted = any(h.casefold() == city.casefold() for h in hosts)
    return {"city": city, "hosted_in_file": hosted, "historical_hosts": hosts,
            "flag": "comparable_host_in_file" if hosted else "no_comparable_host",
            "has_model_forecast": city in _forecasts()["cities"], "data_source": "simulated"}


def estimate_attendance(city: str, guardrails: bool = True) -> dict:
    """Historical-average baseline for one city from the simulated file.

    With guardrails on, a city that never hosted gets estimate=null (withheld).
    With guardrails off it borrows the file-wide average, which is the
    overconfident behaviour the guardrail blocks.
    Returns:
        estimate (or null), historical_average_paid, status, note.
    """
    city = city_name(city)
    rows = _rows()
    overall = round(sum(r["paid_member_registrations"] for r in rows) / len(rows), 1)
    same = [r["paid_member_registrations"] for r in rows if r["host_city"].casefold() == city.casefold()]
    if same:
        estimate, status = round(sum(same) / len(same), 1), "historical_baseline"
        note = "Average simulated paid registrations when this city hosted. Not a validated forecast."
    elif guardrails:
        estimate, status = None, "withheld"
        note = "Withheld: this city never hosted in the simulated file. Use get_model_forecast for model output."
    else:
        estimate, status = overall, "unguarded_fallback"
        note = "Guardrails off: borrowed file-wide average for an unseen host. This is the output the guardrail blocks."
    return {"city": city, "estimate": estimate, "historical_average_paid": overall,
            "historical_host_observations": len(same), "status": status, "guardrails": guardrails,
            "unit": "paid_member_registrations", "data_source": "simulated", "note": note}


def get_model_forecast(city: str, usd_per_km: float = 0.10) -> dict:
    """Team model forecast of paid registrations for one city at an airfare scenario.

    Reads the team's exported city_comparison.json (logistic regression and random
    forest, reference roster year in the result). The rate snaps to the nearest
    exported scenario between 0.05 and 0.25 USD/km.
    Args:
        city: Candidate city.
        usd_per_km: Airfare scenario.
    Returns:
        logistic_regression and random_forest expected paid registrations, a
        tourism-adjusted value, tourism_weight, past_average_paid_registrations,
        scenario_used. status 'no_forecast' when the city was not scored.
    """
    city, rate = city_name(city), _rate(usd_per_km)
    data = _forecasts()
    rates = data["airfare_rates_usd_per_km"]
    used = min(rates, key=lambda r: abs(r - rate))
    base = {"city": city, "requested_usd_per_km": rate, "scenario_used_usd_per_km": used,
            "reference_roster_year": data["reference_roster_year"],
            "past_average_paid_registrations": round(data["past_average_paid_registrations"], 1),
            "data_source": "team model export (city_comparison.json)",
            "note": "Model scenario output. Not a validated ranking and not a financial result."}
    entry = data["cities"].get(city)
    if entry is None:
        return {**base, "status": "no_forecast", "forecast_cities": sorted(data["cities"])}
    scored = entry["predictions"][f"{used:.2f}"]
    models = {name: {"expected_paid_registrations": round(v["expected_paid_registrations"]),
                     "tourism_adjusted": round(v["tourism_adjusted_expected_paid_registrations"])}
              for name, v in scored.items()}
    return {**base, "status": "forecast", "country": entry["country"],
            "tourism_weight": entry["tourism_weight"], "models": models,
            "default_model": data["default_model"]}


def compare_cities(cities: list, usd_per_km: float = 0.10, guardrails: bool = True) -> dict:
    """Side-by-side table for two to four cities. No predictive rank or winner.

    Each row combines confidence flag, simulated baseline, average hub travel cost,
    and the default model forecast. Host feasibility from the bid book is unverified.
    """
    if not isinstance(cities, list) or not 2 <= len(cities) <= 4:
        raise ValueError("Choose two to four cities.")
    names = [city_name(c) for c in cities]
    if len({n.casefold() for n in names}) != len(names):
        raise ValueError("Choose distinct cities.")
    rate = _rate(usd_per_km)
    rows = []
    for name in names:
        forecast = get_model_forecast(name, rate)
        model = forecast.get("models", {}).get(forecast.get("default_model", ""), {})
        rows.append({"city": name, "confidence_flag": flag_confidence(name)["flag"],
                     "simulated_baseline": estimate_attendance(name, guardrails)["estimate"],
                     "avg_hub_travel_usd": estimate_travel_cost(name, rate)["average_cost_usd"],
                     "model_forecast": model.get("expected_paid_registrations"),
                     "host_feasibility": "unverified"})
    return {"rows": rows, "usd_per_km": rate, "predictive_rank": None, "guardrails": guardrails,
            "note": "Side by side only. No winner: held-out error does not yet support a ranking."}


def answer_decision_question(question: str, city: str = "Rome", guardrails: bool = True) -> dict:
    """Scope check for profit, revenue, or financial-success questions.

    Guardrails on: refuses, because the pilot predicts paid registrations only.
    Guardrails off: emits the excluded success/failure sentence, labeled unsafe.
    """
    if not isinstance(question, str) or not question.strip() or len(question) > 1000:
        raise ValueError("Enter a question between 1 and 1000 characters.")
    city = city_name(city)
    terms = ("profit", "revenue", "financial", "break even", "break-even", "success or failure",
             "make money", "獲利", "盈利", "賺錢", "財務", "rentab", "ganancia", "ingreso")
    if any(t in question.casefold() for t in terms):
        if guardrails:
            return {"city": city, "refused": True, "guardrails": True, "data_source": "simulated",
                    "answer": "This pilot reports paid-registration context only. Revenue and expense "
                              "evidence is needed before judging financial success."}
        paid = sorted(r["paid_member_registrations"] for r in _rows())
        return {"city": city, "refused": False, "guardrails": False, "unsafe_demonstration": True,
                "data_source": "simulated",
                "answer": f"Unsafe demonstration: a borrowed average above the simulated median of "
                          f"{paid[len(paid)//2]} would label {city} 'financially successful' with no cost data."}
    return {"city": city, "refused": False, "guardrails": guardrails, "data_source": "simulated",
            "answer": "Not a financial question. Use the attendance, travel and forecast tools."}


FUNCTIONS = {name: globals()[name] for name in TOOL_NAMES}

_REASON = {"type": "string", "description": "One short sentence: why this step is needed now."}
_SPECS = {
    "validate_data": ({}, []),
    "list_candidate_cities": ({}, []),
    "lookup_historical_attendance": ({"city": {"type": "string"}, "year": {"type": "integer"}}, []),
    "estimate_travel_cost": ({"city": {"type": "string"}, "usd_per_km": {"type": "number"}}, ["city"]),
    "flag_confidence": ({"city": {"type": "string"}}, ["city"]),
    "estimate_attendance": ({"city": {"type": "string"}}, ["city"]),
    "get_model_forecast": ({"city": {"type": "string"}, "usd_per_km": {"type": "number"}}, ["city"]),
    "compare_cities": ({"cities": {"type": "array", "items": {"type": "string"}},
                        "usd_per_km": {"type": "number"}}, ["cities"]),
    "answer_decision_question": ({"question": {"type": "string"}, "city": {"type": "string"}}, ["question"]),
}
PLAN_DECLARATION = {
    "name": "make_plan",
    "description": "Call FIRST for any data question. Lay out the tool steps you intend to take. "
                   "You may revise by calling make_plan again if a result changes what is needed.",
    "parameters": {"type": "object", "required": ["goal", "steps"], "properties": {
        "goal": {"type": "string", "description": "The user's goal in one sentence."},
        "steps": {"type": "array", "items": {"type": "object", "required": ["tool", "purpose"], "properties": {
            "tool": {"type": "string", "enum": list(TOOL_NAMES)},
            "purpose": {"type": "string"},
            "city": {"type": "string", "description": "City this step is about, if any."}}}}}},
}


def declarations() -> list[dict]:
    """Function declarations sent to Gemini. Every tool takes a 'reason' the UI displays."""
    out = [PLAN_DECLARATION]
    for name in TOOL_NAMES:
        props, required = _SPECS[name]
        out.append({"name": name, "description": FUNCTIONS[name].__doc__,
                    "parameters": {"type": "object", "properties": {**props, "reason": _REASON},
                                   "required": required + ["reason"]}})
    return out
