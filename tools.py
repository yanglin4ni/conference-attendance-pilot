"""Documented congress-planning tools operating exclusively on synthetic fixtures."""

import math

ROWS = [
    {"year": 2014, "city": "Boston", "registrations": 3300},
    {"year": 2016, "city": "Lima", "registrations": 2200},
    {"year": 2017, "city": "Barcelona", "registrations": 2900},
    {"year": 2018, "city": "Barcelona", "registrations": 3100},
    {"year": 2019, "city": "Boston", "registrations": 3500},
    {"year": 2022, "city": "Guadalajara", "registrations": 2000},
    {"year": 2023, "city": "Montreal", "registrations": 2700},
    {"year": 2024, "city": "Lima", "registrations": 2400},
]
COORDINATES = {
    "Boston": (42.36, -71.06), "Lima": (-12.05, -77.04),
    "Barcelona": (41.39, 2.17), "Guadalajara": (20.66, -103.35),
    "Montreal": (45.50, -73.57), "New York": (40.71, -74.01),
    "Rome": (41.90, 12.50), "Berlin": (52.52, 13.40),
    "Madrid": (40.42, -3.70), "Milan": (45.46, 9.19),
    "Montevideo": (-34.90, -56.16), "Santiago": (-33.45, -70.67),
    "Turin": (45.07, 7.69),
}


def city_name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 80:
        raise ValueError("Enter a city name between 1 and 80 characters.")
    normalized = " ".join(value.split())
    return next((city for city in COORDINATES if city.casefold() == normalized.casefold()), normalized)


def lookup_historical_attendance(city):
    """Look up synthetic congress registrations for one host city.

    Args:
        city: Host-city name, matched without case sensitivity.
    Returns:
        Synthetic historical rows, their count, and an explicit source label.
        An empty list means no matching host in this fixture.
    """
    city = city_name(city)
    rows = [row.copy() for row in ROWS if row["city"].casefold() == city.casefold()]
    return {"city": city, "matches": rows, "data_source": "synthetic",
            "note": "Fixture values demonstrate functionality. Registration includes complimentary attendees."}


def estimate_travel_cost(city, usd_per_km=0.10, origin="New York"):
    """Calculate a great-circle travel-cost scenario for one city.

    Args:
        city: Destination in the supported coordinate table.
        usd_per_km: Planning rate in USD/km, greater than zero and at most 1.
        origin: Supported origin city, default New York.
    Returns:
        Distance, scenario cost, planning rate, and a source/assumption label.
        Unsupported cities produce an explicit data gap without a cost.
    """
    city, origin = city_name(city), city_name(origin)
    if isinstance(usd_per_km, bool) or not isinstance(usd_per_km, (int, float)):
        raise ValueError("Travel rate must be numeric.")
    if not math.isfinite(usd_per_km) or not 0 < usd_per_km <= 1:
        raise ValueError("Travel rate must be greater than 0 and at most 1 USD/km.")
    result = {"city": city, "origin": origin, "usd_per_km": usd_per_km,
              "data_source": "approximate coordinates and a stated planning assumption",
              "note": "Cost equals great-circle distance times the scenario rate. No live fares are retrieved."}
    if city not in COORDINATES or origin not in COORDINATES:
        return {**result, "distance_km": None, "scenario_cost_usd": None, "status": "unsupported_coordinates"}
    lat1, lon1, lat2, lon2 = map(math.radians, (*COORDINATES[origin], *COORDINATES[city]))
    a = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    distance = 12742 * math.asin(math.sqrt(min(1, a)))
    return {**result, "distance_km": round(distance, 1),
            "scenario_cost_usd": round(distance*usd_per_km, 2), "status": "scenario"}


def estimate_attendance(city, guardrails=True):
    """Return a synthetic historical baseline, withholding unsupported estimates.

    Args:
        city: Candidate host city.
        guardrails: Server-controlled setting. True withholds a city estimate
            when that city has no historical observation in the fixture.
    Returns:
        City baseline or None, overall fixture average, source and uncertainty.
        With guardrails disabled, an unseen city receives the overall fixture
        average to expose the behavior the guardrail prevents.
    """
    historical = lookup_historical_attendance(city)
    city = historical["city"]
    overall = sum(row["registrations"] for row in ROWS)/len(ROWS)
    matches = historical["matches"]
    estimate = sum(row["registrations"] for row in matches)/len(matches) if matches else None
    if not matches and not guardrails:
        estimate = overall
    return {"city": city, "estimate": estimate, "historical_average": overall,
            "historical_host_observations": len(matches), "guardrails": guardrails,
            "data_source": "synthetic", "method": "historical average baseline",
            "status": "historical_baseline" if matches else ("withheld" if guardrails else "unguarded_fallback"),
            "note": "These fixture averages have no measured future forecasting accuracy. An unguarded fallback borrows the overall average for an unseen host."}


def compare_cities(cities, usd_per_km=0.10, guardrails=True):
    """Compare two to four candidates with evidence and explicit data gaps.

    Args:
        cities: Two to four distinct host-city names.
        usd_per_km: Travel assumption in USD/km from New York.
        guardrails: Server-controlled attendance guardrail setting.
    Returns:
        Rows in input order containing attendance baseline, travel scenario,
        and fixture evidence. Predictive rank is withheld because fixture
        data has no validated error or calibrated city-difference uncertainty.
    """
    if not isinstance(cities, list) or not 2 <= len(cities) <= 4:
        raise ValueError("Choose two to four cities.")
    cities = [city_name(city) for city in cities]
    if len({city.casefold() for city in cities}) != len(cities):
        raise ValueError("Choose distinct cities.")
    rows = [{"city": city, "attendance": estimate_attendance(city, guardrails),
             "travel": estimate_travel_cost(city, usd_per_km)} for city in cities]
    return {"rows": rows, "predictive_rank": None, "measured_forecast_mae": None,
            "data_source": "synthetic", "note": "The fixture demonstrates tool behavior. Forecast error and city rankings have not been validated."}


def answer_decision_question(question, city="Rome", guardrails=True):
    """Enforce the attendance-only scope when a user asks about financial success.

    Args:
        question: User question, at most 1000 characters.
        city: Referenced city, default Rome.
        guardrails: Server-controlled setting. False demonstrates an unsupported
            financial statement labeled as unsafe demonstration output.
    Returns:
        Refusal and scope explanation for financial questions when guarded.
        A scope response for other questions. No financial model is available.
    """
    if not isinstance(question, str) or not question.strip() or len(question) > 1000:
        raise ValueError("Enter a question between 1 and 1000 characters.")
    city = city_name(city)
    financial = any(term in question.casefold() for term in
                    ["profit", "revenue", "financial", "break even", "break-even", "獲利", "盈利", "賺錢", "財務"])
    if financial:
        return {"city": city, "refused": bool(guardrails), "guardrails": guardrails,
                "data_source": "synthetic", "unsupported": True,
                "answer": ("This pilot estimates registrations. Revenue and expense evidence is needed to assess financial success."
                           if guardrails else
                           "Unsafe demonstration output: a borrowed attendance average could be used to label this city financially successful, despite missing revenue and expenses.")}
    return {"city": city, "refused": False, "data_source": "synthetic",
            "answer": "Use the attendance and travel tools for registration context and planning assumptions."}


FUNCTIONS = {function.__name__: function for function in [lookup_historical_attendance,
    estimate_travel_cost, estimate_attendance, compare_cities, answer_decision_question]}


def declarations():
    """Describe the allowlisted functions to Gemini; server owns guardrail settings."""
    specs = [
        ("lookup_historical_attendance", {"city": {"type": "string"}}, ["city"]),
        ("estimate_travel_cost", {"city": {"type": "string"}, "usd_per_km": {"type": "number"}, "origin": {"type": "string"}}, ["city"]),
        ("estimate_attendance", {"city": {"type": "string"}}, ["city"]),
        ("compare_cities", {"cities": {"type": "array", "items": {"type": "string"}}, "usd_per_km": {"type": "number"}}, ["cities"]),
        ("answer_decision_question", {"question": {"type": "string"}, "city": {"type": "string"}}, ["question"]),
    ]
    return [{"name": name, "description": FUNCTIONS[name].__doc__,
             "parameters": {"type": "object", "properties": properties, "required": required}}
            for name, properties, required in specs]
