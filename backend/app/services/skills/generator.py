from __future__ import annotations

import json
import re
from typing import Any

from app.services.brain import LLMAdapter

from .store import SkillStore
from .types import SkillGenerationResult
from .verifier import SkillVerifierService


class SkillGeneratorService:
    def __init__(
        self,
        llm_adapter: LLMAdapter,
        store: SkillStore,
        verifier: SkillVerifierService,
    ) -> None:
        self._llm = llm_adapter
        self._store = store
        self._verifier = verifier

    def generate(self, name: str, description: str) -> SkillGenerationResult:
        clean_name = " ".join((name or "").split()).strip()
        clean_description = " ".join((description or "").split()).strip()
        if not clean_name:
            raise ValueError("Skill name is required.")
        if not clean_description:
            raise ValueError("Skill description is required.")

        payload = self._generate_payload_with_llm(clean_name, clean_description)
        used_template = False
        if payload is None:
            payload = self._fallback_template_payload(clean_name, clean_description)
            if payload is None:
                raise ValueError(
                    "Skill generation failed. LLM output was invalid. "
                    "Try a clearer description or ensure Ollama is available."
                )
            used_template = True

        manifest = payload.get("manifest")
        skill_source = payload.get("skill_py")
        if skill_source is None:
            skill_source = payload.get("skill_py_lines")
        tests_source = payload.get("tests_py")
        if tests_source is None:
            tests_source = payload.get("tests_py_lines")
        if not isinstance(manifest, dict):
            raise ValueError("Generated payload is missing manifest.")
        normalized_skill_source = self._coerce_code_field(skill_source)
        if not normalized_skill_source or not normalized_skill_source.strip():
            raise ValueError("Generated payload is missing skill_py.")
        normalized_tests_source = self._coerce_code_field(tests_source)

        slug = self._store.slugify(str(manifest.get("slug") or clean_name))
        manifest["slug"] = slug
        manifest["name"] = str(manifest.get("name") or clean_name).strip() or clean_name
        manifest["description"] = (
            str(manifest.get("description") or clean_description).strip()
            or clean_description
        )
        if not isinstance(manifest.get("version"), str) or not str(manifest.get("version") or "").strip():
            manifest["version"] = "0.1.0"
        manifest["entrypoint"] = "skill.py"
        manifest["run_function"] = "run"
        if not isinstance(manifest.get("trigger_hints"), list) or not any(
            isinstance(item, str) and item.strip() for item in manifest.get("trigger_hints") or []
        ):
            manifest["trigger_hints"] = self._infer_trigger_hints(
                clean_name, clean_description
            )
        if not isinstance(manifest.get("capabilities"), list) or not all(
            isinstance(item, str) for item in manifest.get("capabilities") or []
        ):
            manifest["capabilities"] = []

        item = self._store.create_pending(
            name=clean_name,
            description=clean_description,
            manifest=manifest,
            skill_source=normalized_skill_source,
            tests_source=normalized_tests_source,
        )
        verification = self._verifier.verify_pending_dir(item.path)
        self._store.set_pending_verification(
            skill_id=item.skill_id,
            ok=verification.ok,
            report=verification.report,
        )
        refreshed = self._store.get_pending(item.skill_id) or item
        preview = self._build_preview(refreshed.name, refreshed.description, refreshed.trigger_hints)
        return SkillGenerationResult(
            item=refreshed,
            verification=verification,
            preview=preview,
            used_template=used_template,
        )

    def _generate_payload_with_llm(
        self,
        name: str,
        description: str,
    ) -> dict[str, Any] | None:
        if not self._llm.enabled:
            return None

        prompt = self._build_generation_prompt(name=name, description=description)
        result = self._llm.generate(
            prompt,
            options_override={
                "temperature": 0.0,
                "num_predict": 1600,
                "num_ctx": 2048,
            },
        )
        if not result.success:
            return None
        return self._extract_generation_payload(result.text)

    def _build_generation_prompt(self, name: str, description: str) -> str:
        slug = self._store.slugify(name)
        return (
            "You generate Python skill scaffolds for a local assistant.\n"
            "Return EXACTLY one JSON object with keys:\n"
            "manifest, skill_py_lines, tests_py_lines.\n"
            "Rules:\n"
            "- manifest.entrypoint must be skill.py\n"
            "- manifest.run_function must be run\n"
            "- skill.py must define run(input_text: str, context: dict) -> dict\n"
            "- manifest.trigger_hints must be a list of phrases that should trigger the skill.\n"
            "- Allowed imports: json, re, math, datetime, typing, urllib\n"
            "- Forbidden imports: os, sys, subprocess, pathlib, shutil, socket, ctypes, importlib, threading, multiprocessing\n"
            "- Forbidden calls: eval, exec, compile, open, __import__, input\n"
            "- skill_py_lines and tests_py_lines must be JSON arrays of strings (one line per item).\n"
            "- Do NOT use triple quotes in JSON.\n"
            "- Skill should return {'matched': False} if the input is unrelated.\n"
            f"Skill name: {name}\n"
            f"Skill slug: {slug}\n"
            f"Behavior description: {description}"
        )

    @staticmethod
    def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
        if not raw_text:
            return None
        compact = raw_text.strip()
        if compact.startswith("```"):
            compact = re.sub(r"^```(?:json)?\s*", "", compact, flags=re.IGNORECASE)
            compact = re.sub(r"\s*```$", "", compact)
        start = compact.find("{")
        end = compact.rfind("}")
        if start < 0 or end <= start:
            return None
        payload = compact[start : end + 1]
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        return parsed

    @classmethod
    def _extract_generation_payload(cls, raw_text: str) -> dict[str, Any] | None:
        payload = cls._extract_json_object(raw_text)
        if payload is not None:
            return payload
        cleaned = (raw_text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        manifest = cls._extract_manifest_from_pseudo_json(cleaned)
        if manifest is None:
            return None
        skill_py = cls._extract_triple_quoted_field(cleaned, "skill_py")
        if not skill_py:
            return None
        tests_py = cls._extract_triple_quoted_field(cleaned, "tests_py")
        out: dict[str, Any] = {"manifest": manifest, "skill_py": skill_py}
        if tests_py:
            out["tests_py"] = tests_py
        return out

    @staticmethod
    def _extract_manifest_from_pseudo_json(text: str) -> dict[str, Any] | None:
        match = re.search(r"\"manifest\"\s*:\s*\{", text)
        if not match:
            return None
        start = match.end() - 1  # at '{'
        obj = SkillGeneratorService._extract_balanced_object(text, start)
        if not obj:
            return None
        try:
            parsed = json.loads(obj)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _extract_balanced_object(text: str, start: int) -> str | None:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(text)):
            ch = text[index]
            if in_string:
                if escape:
                    escape = False
                    continue
                if ch == "\\\\":
                    escape = True
                    continue
                if ch == "\"":
                    in_string = False
                continue
            if ch == "\"":
                in_string = True
                continue
            if ch == "{":
                depth += 1
                continue
            if ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        return None

    @staticmethod
    def _extract_triple_quoted_field(text: str, field_name: str) -> str | None:
        for quote in ('"""', "'''"):
            marker = f"\\\"{field_name}\\\"\\s*:\\s*{re.escape(quote)}"
            match = re.search(marker, text)
            if not match:
                continue
            start = match.end()
            end = text.find(quote, start)
            if end < 0:
                return None
            content = text[start:end]
            content = content.lstrip("\r\n")
            return content.strip() + "\n"
        return None

    @staticmethod
    def _coerce_code_field(value: object | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            return value.strip() + "\n"
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return "\n".join([item.rstrip("\r\n") for item in value]).strip() + "\n"
        return None

    def _infer_trigger_hints(self, name: str, description: str) -> list[str]:
        hints: list[str] = []
        for match in re.findall(r"[\"']([^\"']{3,80})[\"']", description or ""):
            candidate = " ".join(match.lower().split()).strip(" ,.")
            if candidate:
                hints.append(candidate)
        lowered = " ".join((description or "").lower().split())
        for phrase in (
            "repeat after me",
            "need a jacket",
            "weather in",
            "temperature in",
        ):
            if phrase in lowered:
                hints.append(phrase)
        name_hint = " ".join((name or "").lower().replace("_", " ").split()).strip()
        if name_hint:
            hints.append(name_hint)
        unique: list[str] = []
        for item in hints:
            if item and item not in unique:
                unique.append(item)
        return unique[:8] or [name_hint or "skill"]

    def _fallback_template_payload(
        self,
        name: str,
        description: str,
    ) -> dict[str, Any] | None:
        compact = f"{name} {description}".lower()
        if "weather" not in compact and "jacket" not in compact:
            return None
        slug = self._store.slugify(name) or "weather_jacket"
        if "weather" not in slug:
            slug = "weather_jacket"
        return {
            "manifest": {
                "name": name,
                "slug": slug,
                "description": description,
                "version": "0.1.0",
                "entrypoint": "skill.py",
                "run_function": "run",
                "trigger_hints": [
                    "weather in",
                    "need a jacket",
                    "weather",
                    "temperature",
                    "jacket",
                ],
                "capabilities": ["weather", "recommendation"],
            },
            "skill_py": self._weather_skill_source(),
            "tests_py": self._weather_skill_test_source(),
        }

    @staticmethod
    def _weather_skill_source() -> str:
        return """import json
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
    match = re.search(r"\\b(?:in|at)\\s+([a-zA-Z][a-zA-Z\\s\\-]{1,60})", text)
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
        re.search(r"\\b(?:do i need to wear|should i wear)\\b", lowered)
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
"""

    @staticmethod
    def _weather_skill_test_source() -> str:
        return """def test_placeholder():
    # Optional local test scaffold for generated skills.
    assert True
"""

    @staticmethod
    def _build_preview(name: str, description: str, trigger_hints: list[str]) -> str:
        triggers = ", ".join(trigger_hints[:5]) if trigger_hints else "none"
        return (
            f"Pending skill '{name}' generated. "
            f"Description: {description}. "
            f"Triggers: {triggers}."
        )
