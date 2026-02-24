from __future__ import annotations

import sys
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Callable


@dataclass
class AlarmRecord:
    alarm_id: str
    scheduled_for_utc: datetime
    created_at_utc: datetime
    status: str = "scheduled"
    reminder_sent: bool = False


class AlarmService:
    def __init__(
        self,
        audio_file: Path,
        on_reminder: Callable[[str], None] | None = None,
        on_set_volume_percent: Callable[[int], None] | None = None,
    ) -> None:
        self._audio_file = Path(audio_file)
        self._on_reminder = on_reminder
        self._on_set_volume_percent = on_set_volume_percent
        self._lock = Lock()
        self._running = False
        self._scheduler_thread: Thread | None = None
        self._alarms: dict[str, AlarmRecord] = {}
        self._active_alarm_id: str | None = None
        self._ring_thread: Thread | None = None
        self._ring_stop_event: Event | None = None
        self._last_error: str | None = None

    @property
    def running(self) -> bool:
        return self._running

    @property
    def active_alarm_id(self) -> str | None:
        with self._lock:
            return self._active_alarm_id

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
        self._scheduler_thread = Thread(target=self._scheduler_loop, daemon=True)
        self._scheduler_thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        self.stop_active_alarm()
        thread = self._scheduler_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.8)
        with self._lock:
            self._scheduler_thread = None
            self._alarms.clear()
            self._last_error = None

    def add_alarm(self, scheduled_for_utc: datetime) -> AlarmRecord:
        if scheduled_for_utc.tzinfo is None:
            scheduled_for_utc = scheduled_for_utc.replace(tzinfo=timezone.utc)
        else:
            scheduled_for_utc = scheduled_for_utc.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        alarm = AlarmRecord(
            alarm_id=str(uuid.uuid4()),
            scheduled_for_utc=scheduled_for_utc,
            created_at_utc=now,
            status="scheduled",
            reminder_sent=False,
        )
        with self._lock:
            self._alarms[alarm.alarm_id] = alarm
        return replace(alarm)

    def list_alarms(self) -> tuple[list[AlarmRecord], str | None]:
        with self._lock:
            items = [replace(item) for item in self._alarms.values()]
            active = self._active_alarm_id
        items.sort(key=lambda item: item.scheduled_for_utc)
        return items, active

    def cancel_alarm(self, alarm_id: str) -> tuple[bool, str]:
        alarm_key = (alarm_id or "").strip()
        if not alarm_key:
            return False, "Alarm id is required."
        with self._lock:
            alarm = self._alarms.get(alarm_key)
            if alarm is None:
                return False, "Alarm not found."
            is_active = self._active_alarm_id == alarm_key
            if not is_active:
                del self._alarms[alarm_key]
        if is_active:
            stopped, _ = self.stop_active_alarm()
            if stopped:
                return True, "Alarm cancelled."
            return False, "Could not stop active alarm."
        return True, "Alarm cancelled."

    def cancel_next_alarm(self) -> tuple[bool, str]:
        with self._lock:
            scheduled = sorted(
                (
                    item
                    for item in self._alarms.values()
                    if item.status == "scheduled"
                ),
                key=lambda item: item.scheduled_for_utc,
            )
            if not scheduled:
                return False, "There is no upcoming alarm to cancel."
            target = scheduled[0]
            self._alarms.pop(target.alarm_id, None)
        return True, "Cancelled the upcoming alarm."

    def stop_active_alarm(self) -> tuple[bool, str]:
        with self._lock:
            active_id = self._active_alarm_id
            stop_event = self._ring_stop_event
            ring_thread = self._ring_thread
        if not active_id or stop_event is None:
            return False, "No alarm is ringing right now."
        stop_event.set()
        if ring_thread is not None and ring_thread.is_alive():
            ring_thread.join(timeout=1.6)
        with self._lock:
            self._alarms.pop(active_id, None)
            if self._active_alarm_id == active_id:
                self._active_alarm_id = None
            self._ring_stop_event = None
            self._ring_thread = None
        return True, "Stopped the alarm."

    def _scheduler_loop(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    return
            now = datetime.now(timezone.utc)
            reminders: list[AlarmRecord] = []
            due_ids: list[str] = []

            with self._lock:
                for alarm in self._alarms.values():
                    if alarm.status != "scheduled":
                        continue
                    reminder_time = alarm.scheduled_for_utc - timedelta(minutes=1)
                    if (
                        not alarm.reminder_sent
                        and now >= reminder_time
                        and now < alarm.scheduled_for_utc
                    ):
                        alarm.reminder_sent = True
                        reminders.append(replace(alarm))
                    if now >= alarm.scheduled_for_utc:
                        due_ids.append(alarm.alarm_id)

            for reminder in reminders:
                self._emit_reminder(reminder)

            due_ids.sort(
                key=lambda alarm_id: self._alarms.get(alarm_id, AlarmRecord(
                    alarm_id=alarm_id,
                    scheduled_for_utc=now,
                    created_at_utc=now,
                )).scheduled_for_utc
            )
            for alarm_id in due_ids:
                self._start_due_alarm(alarm_id)

            time.sleep(0.25)

    def _start_due_alarm(self, alarm_id: str) -> None:
        with self._lock:
            alarm = self._alarms.get(alarm_id)
            if alarm is None or alarm.status != "scheduled":
                return
            if self._active_alarm_id is not None:
                return
            alarm.status = "ringing"
            stop_event = Event()
            ring_thread = Thread(
                target=self._ring_worker,
                args=(alarm.alarm_id, stop_event),
                daemon=True,
            )
            self._active_alarm_id = alarm.alarm_id
            self._ring_stop_event = stop_event
            self._ring_thread = ring_thread

        self._set_alarm_volume(80)
        ring_thread.start()

    def _ring_worker(self, alarm_id: str, stop_event: Event) -> None:
        try:
            self._play_alarm_audio(stop_event, duration_seconds=600)
        finally:
            with self._lock:
                self._alarms.pop(alarm_id, None)
                if self._active_alarm_id == alarm_id:
                    self._active_alarm_id = None
                self._ring_stop_event = None
                self._ring_thread = None

    def _emit_reminder(self, alarm: AlarmRecord) -> None:
        if self._on_reminder is None:
            return
        local_time = alarm.scheduled_for_utc.astimezone()
        friendly = local_time.strftime("%I:%M %p").lstrip("0")
        message = f"Reminder: your alarm will ring in one minute, at {friendly}."
        try:
            self._on_reminder(message)
        except Exception as exc:
            with self._lock:
                self._last_error = f"Reminder failed: {exc}"

    def _set_alarm_volume(self, percent: int) -> None:
        if self._on_set_volume_percent is None:
            return
        try:
            self._on_set_volume_percent(max(0, min(100, int(percent))))
        except Exception as exc:
            with self._lock:
                self._last_error = f"Volume set failed: {exc}"

    def _play_alarm_audio(self, stop_event: Event, duration_seconds: int) -> None:
        deadline = time.monotonic() + max(1, int(duration_seconds))
        if sys.platform == "win32" and self._audio_file.exists():
            alias = f"dannyalarm_{uuid.uuid4().hex[:12]}"
            opened = self._mci_send(
                f'open "{self._audio_file}" type mpegvideo alias {alias}'
            )
            if opened is not None:
                try:
                    while not stop_event.is_set() and time.monotonic() < deadline:
                        self._mci_send(f"seek {alias} to start")
                        play_ok = self._mci_send(f"play {alias}")
                        if play_ok is None:
                            break
                        while not stop_event.is_set() and time.monotonic() < deadline:
                            mode = self._mci_send(f"status {alias} mode")
                            if mode is None:
                                break
                            if mode.strip().lower() not in {"playing", "seeking"}:
                                break
                            time.sleep(0.08)
                finally:
                    self._mci_send(f"stop {alias}")
                    self._mci_send(f"close {alias}")
                return

        # Fallback beep if mp3 playback is unavailable.
        self._beep_fallback(stop_event=stop_event, deadline=deadline)

    @staticmethod
    def _beep_fallback(stop_event: Event, deadline: float) -> None:
        if sys.platform != "win32":
            while not stop_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.4)
            return
        try:
            import winsound
        except Exception:
            while not stop_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.4)
            return
        while not stop_event.is_set() and time.monotonic() < deadline:
            try:
                winsound.Beep(1200, 500)
            except Exception:
                break
            time.sleep(0.15)

    @staticmethod
    def _mci_send(command: str) -> str | None:
        if sys.platform != "win32":
            return None
        try:
            import ctypes

            buffer = ctypes.create_unicode_buffer(255)
            rc = ctypes.windll.winmm.mciSendStringW(command, buffer, 254, 0)
            if rc != 0:
                return None
            return buffer.value
        except Exception:
            return None

