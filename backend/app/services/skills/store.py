from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from typing import Any

from .types import SkillPendingDetail, SkillStoredItem


class SkillStore:
    def __init__(self, skills_root: Path | None = None) -> None:
        root = skills_root or (Path.cwd() / "backend" / "app" / "skills")
        self._root = root.resolve()
        self._pending_root = self._root / "pending"
        self._installed_root = self._root / "installed"
        self._pending_root.mkdir(parents=True, exist_ok=True)
        self._installed_root.mkdir(parents=True, exist_ok=True)

    @property
    def pending_root(self) -> Path:
        return self._pending_root

    @property
    def installed_root(self) -> Path:
        return self._installed_root

    @staticmethod
    def slugify(value: str) -> str:
        lowered = re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower())
        lowered = re.sub(r"_+", "_", lowered).strip("_")
        if not lowered:
            return "generated_skill"
        if lowered[0].isdigit():
            lowered = f"skill_{lowered}"
        return lowered[:64]

    def create_pending(
        self,
        name: str,
        description: str,
        manifest: dict[str, Any],
        skill_source: str,
        tests_source: str | None = None,
    ) -> SkillStoredItem:
        slug = self.slugify(str(manifest.get("slug") or name))
        skill_dir = self._pending_root / slug
        if skill_dir.exists():
            shutil.rmtree(skill_dir, ignore_errors=True)
        skill_dir.mkdir(parents=True, exist_ok=True)

        normalized_manifest = self._normalize_manifest(
            manifest=manifest,
            name=name,
            description=description,
            slug=slug,
        )
        (skill_dir / "manifest.json").write_text(
            json.dumps(normalized_manifest, indent=2),
            encoding="utf-8",
        )
        (skill_dir / "skill.py").write_text(skill_source.strip() + "\n", encoding="utf-8")
        if tests_source:
            tests_dir = skill_dir / "tests"
            tests_dir.mkdir(parents=True, exist_ok=True)
            (tests_dir / "test_skill.py").write_text(
                tests_source.strip() + "\n",
                encoding="utf-8",
            )

        meta = {
            "skill_id": slug,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "verified": False,
            "verifier_report": None,
            "status": "pending",
        }
        self._write_meta(skill_dir, meta)
        return self._read_item(skill_dir, status="pending")

    def set_pending_verification(
        self,
        skill_id: str,
        ok: bool,
        report: str,
    ) -> None:
        item = self.get_pending(skill_id)
        if item is None:
            raise ValueError(f"Pending skill not found: {skill_id}")
        meta = self._read_meta(item.path)
        meta["verified"] = bool(ok)
        meta["verifier_report"] = report
        self._write_meta(item.path, meta)

    def get_pending(self, identifier: str) -> SkillStoredItem | None:
        return self._find_item(self._pending_root, identifier, status="pending")

    def get_installed(self, identifier: str) -> SkillStoredItem | None:
        return self._find_item(self._installed_root, identifier, status="installed")

    def get_pending_detail(self, identifier: str) -> SkillPendingDetail | None:
        item = self.get_pending(identifier)
        if item is None:
            return None
        manifest = self._read_manifest(item.path)
        skill_source = (item.path / "skill.py").read_text(encoding="utf-8")
        tests_path = item.path / "tests" / "test_skill.py"
        tests_source = tests_path.read_text(encoding="utf-8") if tests_path.exists() else None
        return SkillPendingDetail(
            item=item,
            manifest=manifest,
            skill_source=skill_source,
            tests_source=tests_source,
        )

    def list_pending(self) -> list[SkillStoredItem]:
        return self._list_items(self._pending_root, status="pending")

    def list_installed(self) -> list[SkillStoredItem]:
        return self._list_items(self._installed_root, status="installed")

    def install_pending(self, skill_id: str) -> SkillStoredItem:
        pending = self.get_pending(skill_id)
        if pending is None:
            raise ValueError(f"Pending skill not found: {skill_id}")
        target = self._installed_root / pending.slug
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(pending.path, target)
        meta = self._read_meta(target)
        meta["status"] = "installed"
        self._write_meta(target, meta)
        shutil.rmtree(pending.path, ignore_errors=True)
        return self._read_item(target, status="installed")

    def remove_installed(self, identifier: str) -> SkillStoredItem | None:
        item = self.get_installed(identifier)
        if item is None:
            return None
        shutil.rmtree(item.path, ignore_errors=True)
        return item

    def _find_item(
        self,
        root: Path,
        identifier: str,
        status: str,
    ) -> SkillStoredItem | None:
        key = " ".join((identifier or "").strip().lower().split())
        if not key:
            return None
        for item in self._list_items(root, status=status):
            aliases = {
                item.skill_id.lower(),
                item.slug.lower(),
                " ".join(item.name.lower().split()),
            }
            if key in aliases:
                return item
        return None

    def _list_items(self, root: Path, status: str) -> list[SkillStoredItem]:
        items: list[SkillStoredItem] = []
        for child in root.iterdir():
            if not child.is_dir():
                continue
            if not (child / "manifest.json").exists() or not (child / "skill.py").exists():
                continue
            try:
                items.append(self._read_item(child, status=status))
            except Exception:
                continue
        return sorted(items, key=lambda item: item.created_at_utc, reverse=True)

    @staticmethod
    def _normalize_manifest(
        manifest: dict[str, Any],
        name: str,
        description: str,
        slug: str,
    ) -> dict[str, Any]:
        trigger_hints = manifest.get("trigger_hints", [])
        if not isinstance(trigger_hints, list):
            trigger_hints = []
        capabilities = manifest.get("capabilities", [])
        if not isinstance(capabilities, list):
            capabilities = []
        return {
            "name": str(manifest.get("name") or name).strip() or name.strip(),
            "slug": slug,
            "description": str(manifest.get("description") or description).strip()
            or description.strip(),
            "version": str(manifest.get("version") or "0.1.0"),
            "entrypoint": "skill.py",
            "run_function": "run",
            "trigger_hints": [str(item).strip() for item in trigger_hints if str(item).strip()],
            "capabilities": [str(item).strip() for item in capabilities if str(item).strip()],
        }

    @staticmethod
    def _meta_path(skill_dir: Path) -> Path:
        return skill_dir / ".meta.json"

    def _read_meta(self, skill_dir: Path) -> dict[str, Any]:
        path = self._meta_path(skill_dir)
        if not path.exists():
            return {
                "skill_id": skill_dir.name,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "verified": False,
                "verifier_report": None,
                "status": "pending",
            }
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_meta(self, skill_dir: Path, meta: dict[str, Any]) -> None:
        self._meta_path(skill_dir).write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _read_manifest(skill_dir: Path) -> dict[str, Any]:
        manifest = json.loads((skill_dir / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json must contain a JSON object.")
        return manifest

    def _read_item(self, skill_dir: Path, status: str) -> SkillStoredItem:
        manifest = self._read_manifest(skill_dir)
        meta = self._read_meta(skill_dir)
        created_raw = str(meta.get("created_at_utc") or "")
        try:
            created = datetime.fromisoformat(created_raw)
        except ValueError:
            created = datetime.now(timezone.utc)
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)

        return SkillStoredItem(
            skill_id=str(meta.get("skill_id") or skill_dir.name),
            name=str(manifest.get("name") or skill_dir.name),
            slug=str(manifest.get("slug") or skill_dir.name),
            description=str(manifest.get("description") or ""),
            status=status,
            created_at_utc=created,
            verified=bool(meta.get("verified", False)),
            verifier_report=(
                str(meta.get("verifier_report"))
                if meta.get("verifier_report") is not None
                else None
            ),
            trigger_hints=[
                str(item).strip()
                for item in (manifest.get("trigger_hints") or [])
                if str(item).strip()
            ],
            capabilities=[
                str(item).strip()
                for item in (manifest.get("capabilities") or [])
                if str(item).strip()
            ],
            path=skill_dir,
        )
