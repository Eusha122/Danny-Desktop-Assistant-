from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import socket
from threading import RLock
from typing import Any, Callable
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


@dataclass
class WeatherResult:
    ok: bool
    message: str
    location: str | None = None
    temp_c: float | None = None
    condition: str | None = None
    should_wear_jacket: bool | None = None
    source: str = "none"
    from_cache: bool = False
    error_category: str | None = None


class WeatherService:
    LOCATION_ALIASES = {
        "rachai": "rajshahi",
        "rachahi": "rajshahi",
        "rajsahi": "rajshahi",
        "rajshai": "rajshahi",
        "rajsai": "rajshahi",
        "rajshahi": "rajshahi",
        "raj shahi": "rajshahi",
        "newyork": "new york",
    }

    _RAIN_HINTS = (
        "rain",
        "drizzle",
        "storm",
        "thunder",
        "snow",
        "sleet",
        "hail",
        "shower",
    )

    def __init__(
        self,
        timeout_seconds: float = 8.0,
        cache_ttl_seconds: int = 600,
        default_location: str = "dhaka",
        cache_file: Path | None = None,
        fetch_json: Callable[[str, float], dict[str, Any]] | None = None,
    ) -> None:
        self._timeout_seconds = max(2.0, float(timeout_seconds))
        self._cache_ttl_seconds = max(30, int(cache_ttl_seconds))
        self._default_location = " ".join((default_location or "dhaka").split()) or "dhaka"
        self._cache_file = cache_file
        self._fetch_json = fetch_json or self._default_fetch_json
        self._lock = RLock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    def handle_query(self, text: str) -> WeatherResult:
        intent = self._parse_intent(text or "")
        if intent is None:
            return WeatherResult(
                ok=False,
                message="Please ask weather with a city, for example: what's the weather in Dhaka?",
                error_category="invalid_query",
            )

        city = self._normalize_location(intent["city"])
        mode = intent["mode"]
        garment = intent.get("garment") or "jacket"
        key = self._cache_key(city)

        data: dict[str, Any] | None = None
        source = "open-meteo"
        primary_error: Exception | None = None
        fallback_error: Exception | None = None

        try:
            data = self._fetch_open_meteo(city)
        except Exception as exc:
            primary_error = exc
            try:
                data = self._fetch_wttr(city)
                source = "wttr"
            except Exception as wttr_exc:
                fallback_error = wttr_exc

        if data is None:
            cached = self._read_cache(key, allow_stale=False)
            if cached is not None:
                message = self._build_message(
                    mode=mode,
                    garment=garment,
                    location=str(cached["location"]),
                    temp_c=float(cached["temp_c"]),
                    condition=str(cached["condition"]),
                    wear=bool(cached["wear"]),
                    from_cache=True,
                )
                return WeatherResult(
                    ok=True,
                    message=message,
                    location=str(cached["location"]),
                    temp_c=float(cached["temp_c"]),
                    condition=str(cached["condition"]),
                    should_wear_jacket=bool(cached["wear"]),
                    source=str(cached.get("source") or "cache"),
                    from_cache=True,
                )

            category = self._classify_error(fallback_error or primary_error)
            if category == "timeout":
                failure_message = (
                    "I could not reach weather services due to a timeout. "
                    "Please try again in a moment."
                )
            elif category == "dns":
                failure_message = (
                    "I could not resolve the weather service address. "
                    "Please check your internet connection."
                )
            else:
                failure_message = (
                    "I could not reach weather services right now. "
                    "Please try again shortly."
                )
            return WeatherResult(
                ok=False,
                message=failure_message,
                error_category=category,
            )

        wear = self._should_wear(
            temp_c=float(data["temp_c"]),
            wind_kmh=float(data["wind_kmh"]),
            precip_mm=float(data["precip_mm"]),
            condition=str(data["condition"]),
        )
        result = {
            "location": str(data["location"]),
            "temp_c": round(float(data["temp_c"]), 1),
            "condition": str(data["condition"]),
            "wear": wear,
            "source": source,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._write_cache(key, result)
        message = self._build_message(
            mode=mode,
            garment=garment,
            location=result["location"],
            temp_c=float(result["temp_c"]),
            condition=result["condition"],
            wear=wear,
            from_cache=False,
        )
        return WeatherResult(
            ok=True,
            message=message,
            location=result["location"],
            temp_c=float(result["temp_c"]),
            condition=result["condition"],
            should_wear_jacket=wear,
            source=source,
            from_cache=False,
        )

    def _parse_intent(self, raw_text: str) -> dict[str, str] | None:
        text = " ".join((raw_text or "").lower().split())
        if not text:
            return None

        trailing_words = r"(?:\s+(?:today|tonight|now|right now|outside|please))?"
        wear_patterns = (
            rf"^(?:do i need to wear|should i wear)\s+(?P<garment>[a-z][a-z\s\-]{{0,30}})\s+(?:in|at|for|of)\s+(?P<city>[a-z][a-z\s\-]{{1,80}}){trailing_words}$",
            rf"^do i need\s+(?:to wear\s+)?(?:a|an)?\s*(?P<garment>[a-z][a-z\s\-]{{0,30}})\s+(?:in|at|for|of)\s+(?P<city>[a-z][a-z\s\-]{{1,80}}){trailing_words}$",
        )
        for pattern in wear_patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            garment = " ".join((match.group("garment") or "").split()).strip(" ,.")
            city = " ".join((match.group("city") or "").split()).strip(" ,.")
            if city:
                return {"mode": "wear", "city": city, "garment": garment or "jacket"}

        weather_patterns = (
            rf"^(?:what(?:'s| is)|how(?:'s| is))\s+(?:the\s+)?weather(?:\s+like)?\s+(?:in|of|for|at)\s+(?P<city>[a-z][a-z\s\-]{{1,80}}){trailing_words}$",
            rf"^weather\s+(?:in|of|for|at)\s+(?P<city>[a-z][a-z\s\-]{{1,80}}){trailing_words}$",
            rf"^temperature\s+(?:in|of|for|at)\s+(?P<city>[a-z][a-z\s\-]{{1,80}}){trailing_words}$",
            rf"^how(?:'s| is)\s+the\s+weather\b(?:\s+(?:in|of|for|at)\s+(?P<city>[a-z][a-z\s\-]{{1,80}}))?{trailing_words}$",
        )
        for pattern in weather_patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            city = " ".join((match.group("city") or "").split()).strip(" ,.")
            city = city or self._default_location
            return {"mode": "weather", "city": city}

        if "weather" in text or "temperature" in text:
            generic_city = self._extract_city_suffix(text)
            return {"mode": "weather", "city": generic_city or self._default_location}

        if "jacket" in text and ("need" in text or "wear" in text):
            generic_city = self._extract_city_suffix(text)
            return {"mode": "wear", "city": generic_city or self._default_location, "garment": "jacket"}

        return None

    @staticmethod
    def _extract_city_suffix(text: str) -> str | None:
        match = re.search(
            r"\b(?:in|at|for|of)\s+([a-z][a-z\s\-]{1,80}?)(?:\s+(?:today|tonight|now|outside|please))?$",
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        city = " ".join((match.group(1) or "").split()).strip(" ,.")
        return city or None

    def _normalize_location(self, city: str) -> str:
        cleaned = " ".join((city or "").lower().split()).strip()
        if not cleaned:
            return self._default_location
        alias = self.LOCATION_ALIASES.get(cleaned)
        if alias:
            return alias
        letters = re.sub(r"[^a-z]", "", cleaned)
        alias = self.LOCATION_ALIASES.get(letters)
        if alias:
            return alias
        return cleaned

    @staticmethod
    def _cache_key(city: str) -> str:
        return re.sub(r"[^a-z0-9]", "", city.lower())

    def _build_message(
        self,
        mode: str,
        garment: str,
        location: str,
        temp_c: float,
        condition: str,
        wear: bool,
        from_cache: bool,
    ) -> str:
        if mode == "wear":
            garment_clean = garment.strip().lower() or "jacket"
            if wear:
                base = (
                    f"In {location}, it's {temp_c:.1f}C with {condition}, "
                    f"so yes, you should wear {garment_clean}."
                )
            else:
                base = (
                    f"In {location}, it's {temp_c:.1f}C with {condition}, "
                    f"so you likely don't need {garment_clean}."
                )
        else:
            base = f"In {location}, it's {temp_c:.1f}C with {condition}."
        if from_cache:
            return (
                "I could not reach live weather services, "
                f"but here is the latest saved weather: {base}"
            )
        return base

    @classmethod
    def _should_wear(
        cls,
        temp_c: float,
        wind_kmh: float,
        precip_mm: float,
        condition: str,
    ) -> bool:
        condition_text = (condition or "").lower()
        wet_or_storm = any(token in condition_text for token in cls._RAIN_HINTS)
        return temp_c <= 18.0 or wind_kmh >= 30.0 or precip_mm >= 0.6 or wet_or_storm

    def _fetch_open_meteo(self, city: str) -> dict[str, Any]:
        geocode_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            f"name={quote(city)}&count=1&language=en&format=json"
        )
        geocode = self._fetch_json(geocode_url, self._timeout_seconds)
        results = geocode.get("results") or []
        if not results:
            raise ValueError(f"Could not resolve location '{city}'.")
        first = results[0]
        lat = first.get("latitude")
        lon = first.get("longitude")
        if lat is None or lon is None:
            raise ValueError(f"Location lookup failed for '{city}'.")
        city_name = str(first.get("name") or city).strip()
        country = str(first.get("country") or "").strip()
        location = f"{city_name}, {country}".strip(", ")

        forecast_url = (
            "https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}"
            "&current=temperature_2m,wind_speed_10m,precipitation,weather_code"
            "&timezone=auto"
        )
        forecast = self._fetch_json(forecast_url, self._timeout_seconds)
        current = forecast.get("current") or {}
        weather_code = int(current.get("weather_code", 0))
        return {
            "location": location,
            "temp_c": float(current.get("temperature_2m", 0.0)),
            "wind_kmh": float(current.get("wind_speed_10m", 0.0)),
            "precip_mm": float(current.get("precipitation", 0.0)),
            "condition": self._weather_code_label(weather_code),
        }

    def _fetch_wttr(self, city: str) -> dict[str, Any]:
        wttr_url = f"https://wttr.in/{quote(city)}?format=j1"
        payload = self._fetch_json(wttr_url, self._timeout_seconds)
        current_list = payload.get("current_condition") or []
        if not current_list:
            raise ValueError("wttr current_condition missing")
        current = current_list[0]
        nearest = (payload.get("nearest_area") or [{}])[0]
        area = ((nearest.get("areaName") or [{}])[0]).get("value") or city
        country = ((nearest.get("country") or [{}])[0]).get("value") or ""
        location = f"{area}, {country}".strip(", ")
        desc = ((current.get("weatherDesc") or [{}])[0]).get("value") or "unknown"
        return {
            "location": location,
            "temp_c": float(current.get("temp_C", 0.0)),
            "wind_kmh": float(current.get("windspeedKmph", 0.0)),
            "precip_mm": float(current.get("precipMM", 0.0)),
            "condition": str(desc),
        }

    @staticmethod
    def _weather_code_label(code: int) -> str:
        labels = {
            0: "clear sky",
            1: "mainly clear",
            2: "partly cloudy",
            3: "overcast",
            45: "fog",
            48: "fog",
            51: "light drizzle",
            53: "moderate drizzle",
            55: "dense drizzle",
            61: "slight rain",
            63: "moderate rain",
            65: "heavy rain",
            71: "slight snow",
            73: "moderate snow",
            75: "heavy snow",
            80: "rain showers",
            81: "rain showers",
            82: "heavy rain showers",
            95: "thunderstorm",
        }
        return labels.get(int(code), "unknown weather")

    @staticmethod
    def _default_fetch_json(url: str, timeout_seconds: float) -> dict[str, Any]:
        request = Request(
            url,
            headers={
                "User-Agent": "DannyAssistant/1.0 (+https://localhost)",
                "Accept": "application/json",
            },
        )
        with urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8")
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise ValueError("Weather payload must be a JSON object.")
        return payload

    @staticmethod
    def _classify_error(exc: Exception | None) -> str:
        if exc is None:
            return "provider_unavailable"
        if isinstance(exc, TimeoutError):
            return "timeout"
        if isinstance(exc, URLError):
            reason = getattr(exc, "reason", None)
            if isinstance(reason, TimeoutError):
                return "timeout"
            if isinstance(reason, socket.gaierror):
                return "dns"
            return "provider_unavailable"
        return "provider_unavailable"

    def _load_cache(self) -> None:
        if self._cache_file is None:
            return
        try:
            if not self._cache_file.exists():
                return
            payload = json.loads(self._cache_file.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                self._cache = {
                    str(key): value
                    for key, value in payload.items()
                    if isinstance(value, dict)
                }
        except Exception:
            self._cache = {}

    def _save_cache(self) -> None:
        if self._cache_file is None:
            return
        try:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            self._cache_file.write_text(
                json.dumps(self._cache, indent=2),
                encoding="utf-8",
            )
        except Exception:
            # Best-effort cache persistence only.
            pass

    def _read_cache(
        self,
        key: str,
        allow_stale: bool,
    ) -> dict[str, Any] | None:
        with self._lock:
            item = self._cache.get(key)
        if not isinstance(item, dict):
            return None
        raw_time = str(item.get("fetched_at_utc") or "").strip()
        if not raw_time:
            return None
        try:
            fetched_at = datetime.fromisoformat(raw_time)
            if fetched_at.tzinfo is None:
                fetched_at = fetched_at.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
        age = datetime.now(timezone.utc) - fetched_at
        if not allow_stale and age > timedelta(seconds=self._cache_ttl_seconds):
            return None
        return item

    def _write_cache(self, key: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._cache[key] = payload
            self._save_cache()
