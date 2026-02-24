from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock


@dataclass
class TodoItem:
    task_id: str
    text: str
    created_at_utc: datetime
    done: bool = False
    done_at_utc: datetime | None = None


class TodoService:
    def __init__(self, file_path: Path) -> None:
        self._file_path = Path(file_path)
        self._lock = RLock()
        self._tasks: list[TodoItem] = []
        self._load()

    def add_task(self, text: str) -> TodoItem:
        clean = " ".join((text or "").split()).strip()
        if not clean:
            raise ValueError("Task text is required.")
        item = TodoItem(
            task_id=str(uuid.uuid4()),
            text=clean,
            created_at_utc=datetime.now(timezone.utc),
        )
        with self._lock:
            self._tasks.append(item)
            self._save_locked()
            return self._clone(item)

    def list_tasks(self, include_done: bool = True) -> list[TodoItem]:
        with self._lock:
            items = [
                self._clone(task)
                for task in self._tasks
                if include_done or not task.done
            ]
        items.sort(key=lambda item: item.created_at_utc)
        return items

    def complete_task(self, selector: str) -> tuple[bool, str, TodoItem | None]:
        with self._lock:
            item = self._find_locked(selector, open_only=True)
            if item is None:
                return False, "Task not found.", None
            item.done = True
            item.done_at_utc = datetime.now(timezone.utc)
            self._save_locked()
            return True, "Task marked done.", self._clone(item)

    def reopen_task(self, selector: str) -> tuple[bool, str, TodoItem | None]:
        with self._lock:
            item = self._find_locked(selector, open_only=False)
            if item is None:
                return False, "Task not found.", None
            item.done = False
            item.done_at_utc = None
            self._save_locked()
            return True, "Task reopened.", self._clone(item)

    def remove_task(self, selector: str) -> tuple[bool, str]:
        with self._lock:
            item = self._find_locked(selector, open_only=False)
            if item is None:
                return False, "Task not found."
            self._tasks = [task for task in self._tasks if task.task_id != item.task_id]
            self._save_locked()
            return True, "Task removed."

    def clear_completed(self) -> int:
        with self._lock:
            before = len(self._tasks)
            self._tasks = [task for task in self._tasks if not task.done]
            removed = before - len(self._tasks)
            if removed:
                self._save_locked()
            return removed

    def clear_all(self) -> int:
        with self._lock:
            count = len(self._tasks)
            self._tasks = []
            self._save_locked()
            return count

    def _find_locked(self, selector: str, open_only: bool) -> TodoItem | None:
        candidates = [task for task in self._tasks if (not open_only or not task.done)]
        if not candidates:
            return None
        needle = " ".join((selector or "").split()).strip().lower()
        if not needle:
            return candidates[-1]
        for task in candidates:
            if task.task_id == needle:
                return task
        if needle.isdigit():
            index = int(needle)
            if index > 0:
                visible = sorted(candidates, key=lambda item: item.created_at_utc)
                if index <= len(visible):
                    return visible[index - 1]
        for task in candidates:
            if needle in task.text.lower():
                return task
        return None

    def _load(self) -> None:
        with self._lock:
            self._tasks = []
            if not self._file_path.exists():
                return
            try:
                raw = json.loads(self._file_path.read_text(encoding="utf-8"))
            except Exception:
                return
            if not isinstance(raw, list):
                return
            for item in raw:
                if not isinstance(item, dict):
                    continue
                task_id = str(item.get("task_id") or "").strip()
                text = str(item.get("text") or "").strip()
                if not task_id or not text:
                    continue
                created_at = self._parse_dt(item.get("created_at_utc"))
                done = bool(item.get("done", False))
                done_at = self._parse_dt(item.get("done_at_utc"))
                self._tasks.append(
                    TodoItem(
                        task_id=task_id,
                        text=text,
                        created_at_utc=created_at or datetime.now(timezone.utc),
                        done=done,
                        done_at_utc=done_at,
                    )
                )

    def _save_locked(self) -> None:
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, object]] = []
        for task in self._tasks:
            row = asdict(task)
            row["created_at_utc"] = task.created_at_utc.astimezone(timezone.utc).isoformat()
            row["done_at_utc"] = (
                task.done_at_utc.astimezone(timezone.utc).isoformat()
                if task.done_at_utc
                else None
            )
            rows.append(row)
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
    def _clone(item: TodoItem) -> TodoItem:
        return TodoItem(
            task_id=item.task_id,
            text=item.text,
            created_at_utc=item.created_at_utc,
            done=item.done,
            done_at_utc=item.done_at_utc,
        )
