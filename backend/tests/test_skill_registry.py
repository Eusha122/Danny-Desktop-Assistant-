from pathlib import Path
import tempfile
import unittest

from app.services.skills.registry import SkillRegistryService
from app.services.skills.store import SkillStore


MANIFEST = {
    "name": "Echo Skill",
    "slug": "echo_skill",
    "description": "Echoes messages.",
    "version": "0.1.0",
    "entrypoint": "skill.py",
    "run_function": "run",
    "trigger_hints": ["echo", "repeat this"],
    "capabilities": ["echo"],
}

SOURCE = """def run(input_text: str, context: dict) -> dict:
    lowered = (input_text or "").lower()
    if "echo" not in lowered and "repeat this" not in lowered:
        return {"matched": False}
    return {"matched": True, "message": f"Echo: {input_text}"}
"""


class SkillRegistryTests(unittest.TestCase):
    def test_load_unload_and_duplicate_slug_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SkillStore(skills_root=root / "skills")
            registry = SkillRegistryService(
                store=store,
                registry_path=root / "skills_registry.json",
            )

            pending = store.create_pending(
                name=MANIFEST["name"],
                description=MANIFEST["description"],
                manifest=MANIFEST,
                skill_source=SOURCE,
            )
            store.set_pending_verification(
                pending.skill_id,
                ok=True,
                report="Verified.",
            )
            installed = registry.install_pending(pending.skill_id)
            loaded_count, errors = registry.reload()
            self.assertEqual(installed.slug, "echo_skill")
            self.assertEqual(errors, [])
            self.assertEqual(loaded_count, 1)
            self.assertIn("echo_skill", registry.list_loaded())
            self.assertIsNone(registry.run_matching_skill("tell me a joke", context={}))

            duplicate_pending = store.create_pending(
                name=MANIFEST["name"],
                description="Updated description",
                manifest=MANIFEST,
                skill_source=SOURCE,
            )
            store.set_pending_verification(
                duplicate_pending.skill_id,
                ok=True,
                report="Verified.",
            )
            registry.install_pending(duplicate_pending.skill_id)
            registry.reload()
            installed_items = registry.list_installed()
            self.assertEqual(len(installed_items), 1)
            self.assertEqual(installed_items[0].slug, "echo_skill")

            removed = registry.remove_installed("echo_skill")
            self.assertIsNotNone(removed)
            loaded_count, errors = registry.reload()
            self.assertEqual(errors, [])
            self.assertEqual(loaded_count, 0)
            self.assertEqual(registry.list_loaded(), [])


if __name__ == "__main__":
    unittest.main()
