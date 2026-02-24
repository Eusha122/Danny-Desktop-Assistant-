from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from .store import SkillStore
from .types import SkillExecutionResult, SkillStoredItem


@dataclass
class _LoadedSkill:
    item: SkillStoredItem
    manifest: dict[str, Any]
    module: ModuleType
    run_fn: Callable[[str, dict[str, Any]], dict[str, Any]]


class SkillRegistryService:
    def __init__(
        self,
        store: SkillStore,
        registry_path: Path | None = None,
    ) -> None:
        self._store = store
        self._registry_path = (
            registry_path or (Path.cwd() / "config" / "skills_registry.json")
        ).resolve()
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._loaded: dict[str, _LoadedSkill] = {}
        if not self._registry_path.exists():
            self._write_registry({"version": 1, "skills": []})
        self.reload()

    @property
    def loaded_count(self) -> int:
        return len(self._loaded)

    def list_loaded(self) -> list[str]:
        return sorted(self._loaded.keys())

    def list_pending(self) -> list[SkillStoredItem]:
        return self._store.list_pending()

    def list_installed(self) -> list[SkillStoredItem]:
        return self._store.list_installed()

    def install_pending(self, skill_id: str) -> SkillStoredItem:
        installed = self._store.install_pending(skill_id)
        registry = self._read_registry()
        skills = self._registry_items(registry)
        skills = [item for item in skills if item.get("slug") != installed.slug]
        skills.append(
            {
                "slug": installed.slug,
                "name": installed.name,
                "enabled": True,
                "installed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        registry["skills"] = skills
        self._write_registry(registry)
        self.reload()
        return installed

    def remove_installed(self, identifier: str) -> SkillStoredItem | None:
        removed = self._store.remove_installed(identifier)
        if removed is None:
            return None
        registry = self._read_registry()
        registry["skills"] = [
            item
            for item in self._registry_items(registry)
            if str(item.get("slug", "")) != removed.slug
        ]
        self._write_registry(registry)
        self.reload()
        return removed

    def get_pending(self, identifier: str):
        return self._store.get_pending(identifier)

    def get_pending_detail(self, identifier: str):
        return self._store.get_pending_detail(identifier)

    def reload(self) -> tuple[int, list[str]]:
        errors: list[str] = []
        self._loaded = {}
        installed = self._store.list_installed()
        registry = self._read_registry()
        entries = self._registry_items(registry)

        enabled_map: dict[str, bool] = {}
        for entry in entries:
            slug = str(entry.get("slug") or "").strip()
            if not slug:
                continue
            enabled_map[slug] = bool(entry.get("enabled", True))

        normalized_entries: list[dict[str, Any]] = []
        for item in installed:
            enabled = enabled_map.get(item.slug, True)
            normalized_entries.append(
                {
                    "slug": item.slug,
                    "name": item.name,
                    "enabled": enabled,
                    "installed_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            if not enabled:
                continue
            try:
                loaded = self._load_installed_skill(item)
                self._loaded[item.slug] = loaded
            except Exception as exc:
                errors.append(f"{item.slug}: {exc}")

        registry["skills"] = normalized_entries
        self._write_registry(registry)
        return len(self._loaded), errors

    def run_matching_skill(
        self,
        input_text: str,
        context: dict[str, Any] | None = None,
    ) -> SkillExecutionResult | None:
        if not input_text:
            return None
        context = context or {}
        text = " ".join(input_text.lower().split())
        if not text:
            return None

        scored: list[tuple[int, _LoadedSkill]] = []
        for loaded in self._loaded.values():
            score = self._match_score(text, loaded.item)
            if score <= 0:
                continue
            scored.append((score, loaded))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        for _, loaded in scored:
            try:
                result = loaded.run_fn(input_text, context)
            except Exception:
                continue
            if not isinstance(result, dict):
                continue
            matched = bool(result.get("matched", True))
            if not matched:
                continue
            return SkillExecutionResult(item=loaded.item, output=result)
        return None

    def _load_installed_skill(self, item: SkillStoredItem) -> _LoadedSkill:
        manifest_path = item.path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json must contain a JSON object")
        entrypoint = str(manifest.get("entrypoint") or "skill.py")
        run_function = str(manifest.get("run_function") or "run")
        module_path = item.path / entrypoint
        if not module_path.exists():
            raise ValueError(f"Missing entrypoint: {entrypoint}")

        module_name = (
            f"danny_skill_{item.slug}_{int(datetime.now(timezone.utc).timestamp() * 1000)}"
        )
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            raise ValueError("Could not create module spec")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        run_fn = getattr(module, run_function, None)
        if not callable(run_fn):
            raise ValueError(f"Entrypoint missing callable '{run_function}'")
        return _LoadedSkill(
            item=item,
            manifest=manifest,
            module=module,
            run_fn=run_fn,
        )

    @staticmethod
    def _match_score(text: str, item: SkillStoredItem) -> int:
        score = 0
        for hint in item.trigger_hints:
            if hint and hint.lower() in text:
                score += 2
        slug_tokens = [token for token in item.slug.split("_") if token]
        if slug_tokens and any(token in text for token in slug_tokens):
            score += 1
        name_tokens = [token for token in item.name.lower().split() if token]
        if name_tokens and any(token in text for token in name_tokens):
            score += 1
        return score

    def _read_registry(self) -> dict[str, Any]:
        try:
            payload = json.loads(self._registry_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {"version": 1, "skills": []}
        if not isinstance(payload, dict):
            payload = {"version": 1, "skills": []}
        if "skills" not in payload:
            payload["skills"] = []
        return payload

    def _write_registry(self, payload: dict[str, Any]) -> None:
        self._registry_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _registry_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
        items = payload.get("skills")
        if not isinstance(items, list):
            return []
        out: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, dict):
                out.append(item)
        return out
