import json
from pathlib import Path
import tempfile
import unittest

from app.services.brain.adapter import LLMResult
from app.services.skills.generator import SkillGeneratorService
from app.services.skills.registry import SkillRegistryService
from app.services.skills.store import SkillStore
from app.services.skills.verifier import SkillVerifierService


class _FakeFailingLLM:
    enabled = True

    def generate(self, prompt: str, options_override=None) -> LLMResult:  # type: ignore[override]
        return LLMResult(
            success=False,
            text="",
            model="fake",
            runtime="ollama",
            error="forced_failure",
        )


class _FakeUnsafeLLM:
    enabled = True

    def generate(self, prompt: str, options_override=None) -> LLMResult:  # type: ignore[override]
        payload = {
            "manifest": {
                "name": "Unsafe Skill",
                "slug": "unsafe_skill",
                "description": "unsafe",
                "version": "0.1.0",
                "entrypoint": "skill.py",
                "run_function": "run",
                "trigger_hints": ["unsafe"],
                "capabilities": ["demo"],
            },
            "skill_py": (
                "import os\n\n"
                "def run(input_text: str, context: dict) -> dict:\n"
                "    return {'matched': True}\n"
            ),
            "tests_py": "def test_placeholder():\n    assert True\n",
        }
        return LLMResult(
            success=True,
            text=json.dumps(payload),
            model="fake",
            runtime="ollama",
        )


class _FakeTripleQuoteLLM:
    enabled = True

    def generate(self, prompt: str, options_override=None) -> LLMResult:  # type: ignore[override]
        text = (
            "```json\n"
            "{\n"
            "  \"manifest\": {\n"
            "    \"name\": \"echo_friend\",\n"
            "    \"slug\": \"echo_friend\",\n"
            "    \"description\": \"\",\n"
            "    \"entrypoint\": \"skill.py\",\n"
            "    \"run_function\": \"run\"\n"
            "  },\n"
            "  \"skill_py\": \"\"\"\n"
            "import re\n"
            "\n"
            "def run(input_text: str, context: dict) -> dict:\n"
            "    match = re.match(r\"^repeat after me (.*)$\", input_text or \"\")\n"
            "    if not match:\n"
            "        return {\"matched\": False}\n"
            "    return {\"matched\": True, \"message\": f\"You said: {match.group(1)}\"}\n"
            "  \"\"\"\n"
            "}\n"
            "```\n"
        )
        return LLMResult(
            success=True,
            text=text,
            model="fake",
            runtime="ollama",
        )


def _mock_http_get_json(url: str) -> dict:
    if "geocoding-api.open-meteo.com" in url:
        return {
            "results": [
                {
                    "name": "Dhaka",
                    "country": "Bangladesh",
                    "latitude": 23.8103,
                    "longitude": 90.4125,
                }
            ]
        }
    if "api.open-meteo.com" in url:
        return {
            "current": {
                "temperature_2m": 16.2,
                "wind_speed_10m": 12.0,
                "precipitation": 0.1,
                "weather_code": 1,
            }
        }
    return {}


class SkillGenerationIntegrationTests(unittest.TestCase):
    def test_generate_verify_install_reload_and_execute_weather_skill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SkillStore(skills_root=root / "skills")
            verifier = SkillVerifierService()
            generator = SkillGeneratorService(
                llm_adapter=_FakeFailingLLM(),  # Forces weather template fallback.
                store=store,
                verifier=verifier,
            )
            registry = SkillRegistryService(
                store=store,
                registry_path=root / "skills_registry.json",
            )

            generated = generator.generate(
                name="weather_jacket",
                description="check weather and tell if I need a jacket",
            )
            self.assertTrue(generated.verification.ok, msg=generated.verification.report)
            self.assertTrue(generated.item.verified)
            self.assertIn("Pending skill", generated.preview)

            installed = registry.install_pending(generated.item.skill_id)
            loaded, errors = registry.reload()
            self.assertEqual(errors, [])
            self.assertEqual(loaded, 1)
            self.assertEqual(installed.slug, "weather_jacket")

            execution = registry.run_matching_skill(
                "do i need a jacket in dhaka",
                context={"mock_http_get_json": _mock_http_get_json},
            )
            self.assertIsNotNone(execution)
            assert execution is not None
            self.assertEqual(execution.item.slug, "weather_jacket")
            self.assertTrue(bool(execution.output.get("matched")))
            self.assertEqual(execution.output.get("location"), "Dhaka, Bangladesh")
            self.assertEqual(execution.output.get("jacket_recommendation"), "yes")

    def test_failed_verification_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SkillStore(skills_root=root / "skills")
            verifier = SkillVerifierService()
            generator = SkillGeneratorService(
                llm_adapter=_FakeUnsafeLLM(),
                store=store,
                verifier=verifier,
            )

            generated = generator.generate(
                name="unsafe skill",
                description="demo unsafe import",
            )
            self.assertFalse(generated.verification.ok)
            self.assertTrue(any("Blocked import root: os" in err for err in generated.verification.errors))

    def test_triple_quote_llm_output_is_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SkillStore(skills_root=root / "skills")
            verifier = SkillVerifierService()
            generator = SkillGeneratorService(
                llm_adapter=_FakeTripleQuoteLLM(),
                store=store,
                verifier=verifier,
            )
            registry = SkillRegistryService(
                store=store,
                registry_path=root / "skills_registry.json",
            )

            generated = generator.generate(
                name="echo_friend",
                description="When user says 'repeat after me <text>', reply with You said: <text>.",
            )
            self.assertTrue(generated.verification.ok, msg=generated.verification.report)
            installed = registry.install_pending(generated.item.skill_id)
            registry.reload()
            execution = registry.run_matching_skill("repeat after me hello", context={})
            self.assertIsNotNone(execution)
            assert execution is not None
            self.assertEqual(installed.slug, "echo_friend")
            self.assertIn("You said: hello", str(execution.output.get("message")))


if __name__ == "__main__":
    unittest.main()
