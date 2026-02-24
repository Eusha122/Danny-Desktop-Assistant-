import json
from pathlib import Path
import tempfile
import unittest

from app.services.skills.verifier import SkillVerifierService


def _write_skill(
    base: Path,
    manifest: dict,
    source: str,
) -> None:
    base.mkdir(parents=True, exist_ok=True)
    (base / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (base / "skill.py").write_text(source, encoding="utf-8")


class SkillVerifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = SkillVerifierService()
        self.manifest = {
            "name": "Test Skill",
            "slug": "test_skill",
            "description": "test",
            "version": "0.1.0",
            "entrypoint": "skill.py",
            "run_function": "run",
            "trigger_hints": ["test"],
            "capabilities": ["demo"],
        }

    def test_accepts_safe_skill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skill_dir = Path(tmp) / "safe_skill"
            source = (
                "import json\n\n"
                "def run(input_text: str, context: dict) -> dict:\n"
                "    return {'matched': False, 'echo': input_text}\n"
            )
            _write_skill(skill_dir, self.manifest, source)
            result = self.verifier.verify_pending_dir(skill_dir)
            self.assertTrue(result.ok, msg=result.report)

    def test_rejects_blocked_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skill_dir = Path(tmp) / "bad_import"
            source = (
                "import os\n\n"
                "def run(input_text: str, context: dict) -> dict:\n"
                "    return {'matched': True}\n"
            )
            _write_skill(skill_dir, self.manifest, source)
            result = self.verifier.verify_pending_dir(skill_dir)
            self.assertFalse(result.ok)
            self.assertTrue(any("Blocked import root: os" in err for err in result.errors))

    def test_rejects_blocked_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skill_dir = Path(tmp) / "bad_call"
            source = (
                "def run(input_text: str, context: dict) -> dict:\n"
                "    value = eval('1+1')\n"
                "    return {'matched': True, 'value': value}\n"
            )
            _write_skill(skill_dir, self.manifest, source)
            result = self.verifier.verify_pending_dir(skill_dir)
            self.assertFalse(result.ok)
            self.assertTrue(any("Disallowed function call: eval" in err for err in result.errors))

    def test_rejects_invalid_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skill_dir = Path(tmp) / "bad_manifest"
            manifest = dict(self.manifest)
            manifest["run_function"] = "execute"
            source = (
                "def run(input_text: str, context: dict) -> dict:\n"
                "    return {'matched': False}\n"
            )
            _write_skill(skill_dir, manifest, source)
            result = self.verifier.verify_pending_dir(skill_dir)
            self.assertFalse(result.ok)
            self.assertTrue(
                any("manifest.run_function must be 'run'." in err for err in result.errors)
            )


if __name__ == "__main__":
    unittest.main()
