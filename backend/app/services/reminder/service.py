from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread
import time
from typing import Callable


@dataclass
class ReminderItem:
    reminder_id: str
    message: str
    remind_at_utc: datetime
    created_at_utc: datetime
    status: str = "scheduled"
    spoken_at_utc: datetime | None = None


class ReminderService:
    def __init__(
        self,
        file_path: Path,
        on_due: Callable[[str], None] | None = None,
    ) -> None:
        self._file_path = Path(file_path)
        self._on_due = on_due
        self._lock = Lock()
        self._running = False
        self._thread: Thread | None = None
        self._items: dict[str, ReminderItem] = {}
        self._last_error: str | None = None
        self._load()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
        self._thread = Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.9)
        with self._lock:
            self._thread = None

    def add_reminder(self, message: str, remind_at_utc: datetime) -> ReminderItem:
        clean = " ".join((message or "").split()).strip()
        if not clean:
            raise ValueError("Reminder message is required.")
        if remind_at_utc.tzinfo is None:
            remind_at_utc = remind_at_utc.replace(tzinfo=timezone.utc)
        else:
            remind_at_utc = remind_at_utc.astimezone(timezone.utc)
        item = ReminderItem(
            reminder_id=str(uuid.uuid4()),
            message=clean,
            remind_at_utc=remind_at_utc,
            created_at_utc=datetime.now(timezone.utc),
            status="scheduled",
            spoken_at_utc=None,
        )
        with self._lock:
            self._items[item.reminder_id] = item
            self._save_locked()
            return self._clone(item)

    def list_reminders(self, include_done: bool = True) -> list[ReminderItem]:
        with self._lock:
            rows = [
                self._clone(item)
                for item in self._items.values()
                if include_done or item.status == "scheduled"
            ]
        rows.sort(key=lambda item: item.remind_at_utc)
        return rows

    def cancel_reminder(self, selector: str) -> tuple[bool, str, ReminderItem | None]:
        with self._lock:
            item = self._find_locked(selector)
            if item is None:
                return False, "Reminder not found.", None
            item.status = "cancelled"
            self._save_locked()
            return True, "Reminder cancelled.", self._clone(item)

    def cancel_next(self) -> tuple[bool, str, ReminderItem | None]:
        with self._lock:
            scheduled = sorted(
                (item for item in self._items.values() if item.status == "scheduled"),
                key=lambda item: item.remind_at_utc,
            )
            if not scheduled:
                return False, "No upcoming reminders.", None
            item = scheduled[0]
            item.status = "cancelled"
            self._save_locked()
            return True, "Cancelled next reminder.", self._clone(item)

    def clear_done(self) -> int:
        with self._lock:
            before = len(self._items)
            self._items = {
                key: value
                for key, value in self._items.items()
                if value.status == "scheduled"
            }
            removed = before - len(self._items)
            if removed:
                self._save_locked()
            return removed

    def _loop(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    return
                due = sorted(
                    (
                        item
                        for item in self._items.values()
                        if item.status == "scheduled"
                        and item.remind_at_utc <= datetime.now(timezone.utc)
                    ),
                    key=lambda item: item.remind_at_utc,
                )
            for item in due:
                self._trigger(item.reminder_id)
            time.sleep(0.35)

    def _trigger(self, reminder_id: str) -> None:
        with self._lock:
            item = self._items.get(reminder_id)
            if item is None or item.status != "scheduled":
                return
            item.status = "done"
            item.spoken_at_utc = datetime.now(timezone.utc)
            self._save_locked()
            payload = self._clone(item)
        if self._on_due is None:
            return
        text = f"Reminder: {payload.message}"
        try:
            self._on_due(text)
        except Exception as exc:
            with self._lock:
                self._last_error = f"Reminder callback failed: {exc}"

    def _find_locked(self, selector: str) -> ReminderItem | None:
        needle = " ".join((selector or "").split()).strip().lower()
        if not needle:
            return None
        for item in self._items.values():
            if item.reminder_id == needle:
                return item
        scheduled = sorted(
            (item for item in self._items.values() if item.status == "scheduled"),
            key=lambda item: item.remind_at_utc,
        )
        if needle.isdigit():
            index = int(needle)
            if index > 0 and index <= len(scheduled):
                return scheduled[index - 1]
        for item in scheduled:
            if needle in item.message.lower():
                return item
        return None

    def _load(self) -> None:
        with self._lock:
            self._items = {}
            if not self._file_path.exists():
                return
            try:
                raw = json.loads(self._file_path.read_text(encoding="utf-8"))
            except Exception:
                return
            if not isinstance(raw, list):
                return
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                reminder_id = str(entry.get("reminder_id") or "").strip()
                message = str(entry.get("message") or "").strip()
                remind_at = self._parse_dt(entry.get("remind_at_utc"))
                created_at = self._parse_dt(entry.get("created_at_utc"))
                status = str(entry.get("status") or "scheduled").strip().lower()
                spoken_at = self._parse_dt(entry.get("spoken_at_utc"))
                if not reminder_id or not message or remind_at is None or created_at is None:
                    continue
                if status not in {"scheduled", "done", "cancelled"}:
                    status = "scheduled"
                self._items[reminder_id] = ReminderItem(
                    reminder_id=reminder_id,
                    message=message,
                    remind_at_utc=remind_at,
                    created_at_utc=created_at,
                    status=status,
                    spoken_at_utc=spoken_at,
                )

    def _save_locked(self) -> None:
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str | None]] = []
        for item in self._items.values():
            rows.append(
                {
                    "reminder_id": item.reminder_id,
                    "message": item.message,
                    "remind_at_utc": item.remind_at_utc.astimezone(timezone.utc).isoformat(),
                    "created_at_utc": item.created_at_utc.astimezone(timezone.utc).isoformat(),
                    "status": item.status,
                    "spoken_at_utc": (
                        item.spoken_at_utc.astimezone(timezone.utc).isoformat()
                        if item.spoken_at_utc
                        else None
                    ),
                }
            )
        self._file_path.write_text(
            json.dumps(rows, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _parse_dt(value: object) -> datetime | None:
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _clone(item: ReminderItem) -> ReminderItem:
        return ReminderItem(
            reminder_id=item.reminder_id,
            message=item.message,
            remind_at_utc=item.remind_at_utc,
            created_at_utc=item.created_at_utc,
            status=item.status,
            spoken_at_utc=item.spoken_at_utc,
        )
