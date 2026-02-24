from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock


@dataclass
class AssistantPreferences:
    reply_style: str = "auto"
    input_corrections: dict[str, str] | None = None


class PreferencesService:
    ALLOWED_REPLY_STYLES = {"auto", "short", "balanced", "detailed"}
    _DISALLOWED_CORRECTION_SOURCES = {"danny"}

    def __init__(self, file_path: Path) -> None:
        self._file_path = Path(file_path)
        self._lock = RLock()
        self._reply_style = "auto"
        self._input_corrections: dict[str, str] = {}
        self._load()

    def get(self) -> AssistantPreferences:
        with self._lock:
            return AssistantPreferences(
                reply_style=self._reply_style,
                input_corrections=dict(self._input_corrections),
            )

    def set_reply_style(self, style: str) -> AssistantPreferences:
        normalized = " ".join((style or "").lower().split())
        if normalized not in self.ALLOWED_REPLY_STYLES:
            raise ValueError(
                f"Invalid style '{style}'. Use one of: {', '.join(sorted(self.ALLOWED_REPLY_STYLES))}."
            )
        with self._lock:
            self._reply_style = normalized
            self._save_locked()
            return self.get()

    def add_correction(self, wrong: str, right: str) -> AssistantPreferences:
        source = " ".join((wrong or "").split()).strip().lower()
        target = " ".join((right or "").split()).strip()
        if not source or not target:
            raise ValueError("Both source and target phrases are required.")
        if source in self._DISALLOWED_CORRECTION_SOURCES:
            raise ValueError("That correction source is reserved.")
        if source == " ".join(target.lower().split()).strip():
            raise ValueError("Correction must change the text.")
        with self._lock:
            self._input_corrections[source] = target
            self._save_locked()
            return self.get()

    def remove_correction(self, wrong: str) -> bool:
        source = " ".join((wrong or "").split()).strip().lower()
        if not source:
            return False
        with self._lock:
            existed = source in self._input_corrections
            if existed:
                self._input_corrections.pop(source, None)
                self._save_locked()
            return existed

    def apply_input_corrections(self, text: str) -> str:
        corrected = text or ""
        with self._lock:
            pairs = sorted(
                self._input_corrections.items(),
                key=lambda item: len(item[0]),
                reverse=True,
            )
        for source, target in pairs:
            if not source:
                continue
            corrected = re.sub(
                rf"\b{re.escape(source)}\b",
                target,
                corrected,
                flags=re.IGNORECASE,
            )
        return " ".join(corrected.split())

    def _load(self) -> None:
        with self._lock:
            self._reply_style = "auto"
            self._input_corrections = {}
            if not self._file_path.exists():
                return
            try:
                raw = json.loads(self._file_path.read_text(encoding="utf-8"))
            except Exception:
                return
            if not isinstance(raw, dict):
                return
            style = str(raw.get("reply_style", "auto")).strip().lower()
            if style in self.ALLOWED_REPLY_STYLES:
                self._reply_style = style
            corrections = raw.get("input_corrections", {})
            changed = False
            if isinstance(corrections, dict):
                for key, value in corrections.items():
                    if not isinstance(key, str) or not isinstance(value, str):
                        continue
                    src = " ".join(key.lower().split()).strip()
                    dst = " ".join(value.split()).strip()
                    if not src or not dst:
                        continue
                    if src in self._DISALLOWED_CORRECTION_SOURCES:
                        changed = True
                        continue
                    if src == " ".join(dst.lower().split()).strip():
                        # No-op correction is useless and can cause weird UI display.
                        changed = True
                        continue
                    self._input_corrections[src] = dst
            if changed:
                self._save_locked()

    def _save_locked(self) -> None:
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "reply_style": self._reply_style,
            "input_corrections": self._input_corrections,
        }
        self._file_path.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
