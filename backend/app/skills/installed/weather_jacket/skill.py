import json
import re
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen


WEATHER_CODE_MAP = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "heavy freezing rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
}

LOCATION_ALIASES = {
    "rachai": "rajshahi",
    "rachahi": "rajshahi",
    "rajsai": "rajshahi",
    "raj sai": "rajshahi",
    "rajshai": "rajshahi",
    "rajsahi": "rajshahi",
}


def _fetch_json(url: str, context: dict) -> dict:
    mock_fetch = context.get("mock_http_get_json")
    if callable(mock_fetch):
        data = mock_fetch(url)
        if isinstance(data, dict):
            return data
    with urlopen(url, timeout=8) as response:
        return json.loads(response.read().decode("utf-8"))


def _extract_location(text: str) -> str | None:
    match = re.search(r"\b(?:in|at)\s+([a-zA-Z][a-zA-Z\s\-]{1,60})", text)
    if match:
        return match.group(1).strip()
    return None


def _normalize_location(location: str) -> str:
    cleaned = " ".join((location or "").strip().lower().split())
    if not cleaned:
        return location
    alias = LOCATION_ALIASES.get(cleaned)
    if alias:
        return alias
    alpha_key = re.sub(r"[^a-z]", "", cleaned)
    alias = LOCATION_ALIASES.get(alpha_key)
    if alias:
        return alias
    return location


def _build_message(location_label: str, temp: float, condition: str, jacket: str) -> str:
    if jacket == "yes":
        return (
            f"In {location_label}, it's {temp:.1f}C with {condition}, "
            "so yes, you should wear a jacket."
        )
    if jacket == "no":
        return (
            f"In {location_label}, it's {temp:.1f}C with {condition}, "
            "so you likely don't need a jacket."
        )
    return (
        f"I checked {location_label}. It's {temp:.1f}C with {condition}, "
        "but I could not make a jacket recommendation."
    )


def run(input_text: str, context: dict) -> dict:
    text = (input_text or "").strip()
    lowered = text.lower()
    has_weather_term = any(
        token in lowered
        for token in (
            "weather",
            "jacket",
            "temperature",
            "temp",
            "rain",
            "wind",
        )
    )
    has_wear_question = bool(
        re.search(r"\b(?:do i need to wear|should i wear)\b", lowered)
    )
    if not (has_weather_term or has_wear_question):
        return {"matched": False, "reason": "not a weather request"}

    location = (
        _extract_location(text)
        or str(context.get("default_location") or "").strip()
        or "dhaka"
    )
    location = _normalize_location(location)
    try:
        geocode_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            f"name={quote(location)}&count=1&language=en&format=json"
        )
        geocode = _fetch_json(geocode_url, context)
        results = geocode.get("results") or []
        if not results:
            return {
                "matched": True,
                "location": location,
                "temp_c": None,
                "condition_summary": "unknown",
                "jacket_recommendation": "unknown",
                "reason": f"Could not resolve location '{location}'.",
                "message": (
                    f"I couldn't find weather data for {location}. "
                    "Please say the city name again."
                ),
            }
        city = results[0]
        lat = city.get("latitude")
        lon = city.get("longitude")
        display = city.get("name") or location
        country = city.get("country") or ""
        location_label = f"{display}, {country}".strip(", ")

        forecast_url = (
            "https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}"
            "&current=temperature_2m,wind_speed_10m,precipitation,weather_code"
            "&timezone=auto"
        )
        forecast = _fetch_json(forecast_url, context)
        current = forecast.get("current") or {}
        temp = float(current.get("temperature_2m", 0.0))
        wind = float(current.get("wind_speed_10m", 0.0))
        precip = float(current.get("precipitation", 0.0))
        weather_code = int(current.get("weather_code", 0))
        condition = WEATHER_CODE_MAP.get(weather_code, "unknown weather")

        rain_like_codes = {
            51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95
        }
        should_wear_jacket = (
            temp <= 18.0
            or wind >= 30.0
            or precip >= 0.6
            or weather_code in rain_like_codes
        )
        reason_bits = []
        if temp <= 18.0:
            reason_bits.append(f"temperature is {temp:.1f}C")
        if wind >= 30.0:
            reason_bits.append(f"wind is {wind:.1f} km/h")
        if precip >= 0.6:
            reason_bits.append(f"precipitation is {precip:.1f} mm")
        if weather_code in rain_like_codes:
            reason_bits.append(f"condition is {condition}")
        if not reason_bits:
            reason_bits.append(f"temperature is {temp:.1f}C with {condition}")

        jacket = "yes" if should_wear_jacket else "no"
        return {
            "matched": True,
            "location": location_label,
            "temp_c": round(temp, 1),
            "condition_summary": condition,
            "jacket_recommendation": jacket,
            "reason": "; ".join(reason_bits),
            "message": _build_message(location_label, temp, condition, jacket),
        }
    except URLError as exc:
        return {
            "matched": True,
            "location": location,
            "temp_c": None,
            "condition_summary": "unavailable",
            "jacket_recommendation": "unknown",
            "reason": f"Weather lookup failed: {exc}",
            "message": "I could not reach the weather service right now.",
        }
    except Exception as exc:
        return {
            "matched": True,
            "location": location,
            "temp_c": None,
            "condition_summary": "unavailable",
            "jacket_recommendation": "unknown",
            "reason": f"Weather skill error: {exc}",
            "message": "I hit an error while checking the weather.",
        }
