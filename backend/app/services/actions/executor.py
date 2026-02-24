import base64
import ctypes
from difflib import SequenceMatcher
import os
import re
import subprocess
import sys
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from urllib.error import URLError
from urllib.parse import quote_plus, urlparse
from urllib.request import Request, urlopen

from app.models import IntentType
from app.services.intent import ParsedIntent
from app.services.web import WebAutomationService


@dataclass
class ActionResult:
    handled: bool
    executed: bool
    success: bool
    message: str


class ActionExecutor:
    def __init__(
        self,
        app_aliases: dict[str, tuple[str, ...]],
        site_aliases: dict[str, str],
        dry_run: bool = True,
    ) -> None:
        self._app_aliases = {
            k.lower(): self._sanitize_command(v) for k, v in app_aliases.items()
        }
        self._site_aliases = {k.lower(): v for k, v in site_aliases.items()}
        self._dry_run = dry_run
        self._lock = RLock()
        self._web = WebAutomationService(
            profile_dir=Path.cwd() / "config" / "playwright-profile",
            dry_run=dry_run,
        )
        self._last_open_target: str | None = None

    def execute(self, parsed: ParsedIntent) -> ActionResult:
        if parsed.intent == IntentType.OPEN:
            return self._handle_open(parsed.target)
        if parsed.intent == IntentType.OPEN_INBOX:
            return self._handle_open_inbox()
        if parsed.intent == IntentType.SCREEN_HELP:
            return self._handle_screen_help()
        if parsed.intent == IntentType.WINDOW_MANAGE:
            return self._handle_window_manage(parsed.query)
        if parsed.intent == IntentType.SEARCH_WEB:
            return self._handle_search_web(parsed.query)
        if parsed.intent == IntentType.SEARCH_YOUTUBE:
            return self._handle_search_youtube(parsed.query)
        if parsed.intent == IntentType.PLAY_YOUTUBE:
            return self._handle_play_youtube(parsed.query)
        if parsed.intent == IntentType.PLAY_SPOTIFY:
            return self._handle_play_spotify(parsed.query)
        if parsed.intent == IntentType.PAUSE_MEDIA:
            return self._handle_pause_media()
        if parsed.intent == IntentType.SCROLL_UP:
            return self._handle_scroll("up", parsed.query)
        if parsed.intent == IntentType.SCROLL_DOWN:
            return self._handle_scroll("down", parsed.query)
        if parsed.intent == IntentType.CLICK_TARGET:
            return self._handle_click_target(parsed.query)
        if parsed.intent == IntentType.VOLUME_UP:
            return self._handle_volume_adjust(up=True, hint=parsed.query)
        if parsed.intent == IntentType.VOLUME_DOWN:
            return self._handle_volume_adjust(up=False, hint=parsed.query)
        if parsed.intent == IntentType.VOLUME_SET:
            return self._handle_volume_set(parsed.query)
        if parsed.intent == IntentType.VOLUME_MUTE:
            return self._handle_volume_mute(mute=True)
        if parsed.intent == IntentType.VOLUME_UNMUTE:
            return self._handle_volume_mute(mute=False)
        if parsed.intent == IntentType.TYPE_TEXT:
            return self._handle_type_text(parsed.query)
        if parsed.intent == IntentType.BACKSPACE:
            return self._handle_backspace(parsed.query)
        if parsed.intent == IntentType.UNDO:
            return self._handle_undo(parsed.query)
        if parsed.intent == IntentType.DELETE_WORD:
            return self._handle_delete_word(parsed.query)
        if parsed.intent == IntentType.SEND:
            return self._handle_send()
        if parsed.intent == IntentType.CLEAR_EVERYTHING:
            return self._handle_clear_everything()
        return ActionResult(
            handled=False,
            executed=False,
            success=False,
            message="No action to execute for this intent.",
        )

    def screen_context(self) -> dict[str, str]:
        title = self._get_active_window_title()
        clipboard = self._get_clipboard_text()
        return {
            "window_title": title,
            "clipboard_text": clipboard,
        }

    @property
    def dry_run(self) -> bool:
        with self._lock:
            return self._dry_run

    def set_dry_run(self, enabled: bool) -> None:
        with self._lock:
            self._dry_run = bool(enabled)
            self._web.set_dry_run(bool(enabled))

    def close(self) -> None:
        self._web.close()

    def list_app_shortcuts(self) -> dict[str, tuple[str, ...]]:
        with self._lock:
            return dict(self._app_aliases)

    def upsert_app_shortcut(self, name: str, command: list[str] | tuple[str, ...]) -> None:
        normalized = name.strip().lower()
        parts = self._sanitize_command(command)
        if not normalized or not parts:
            raise ValueError("Shortcut name and command are required.")
        with self._lock:
            self._app_aliases[normalized] = parts

    def remove_app_shortcut(self, name: str) -> bool:
        normalized = name.strip().lower()
        with self._lock:
            return self._app_aliases.pop(normalized, None) is not None

    def type_text(self, text: str) -> ActionResult:
        return self._handle_type_text(text)

    def paste_text(self, text: str) -> ActionResult:
        return self._handle_paste_text(text)

    def backspace(self, count: int = 1) -> ActionResult:
        return self._handle_backspace(str(count))

    def undo(self, steps: int = 1) -> ActionResult:
        return self._handle_undo(str(steps))

    def open_direct_url(self, url: str, success_message: str | None = None) -> ActionResult:
        result = self._open_url(url)
        if result.success and success_message:
            result.message = success_message
        return result

    def set_system_volume_percent(self, percent: int, force: bool = False) -> ActionResult:
        target = max(0, min(100, int(percent)))
        if not force:
            return self._handle_volume_set(str(target))
        with self._lock:
            previous = self._dry_run
            self._dry_run = False
        try:
            return self._handle_volume_set(str(target))
        finally:
            with self._lock:
                self._dry_run = previous

    def youtube_candidates(self, query: str, limit: int = 5) -> list[tuple[str, str]]:
        html = self._fetch_url_html(
            "https://www.youtube.com/results?"
            f"search_query={quote_plus(query)}"
        )
        if not html:
            return []
        return self._parse_youtube_candidates_from_html(html, limit=limit)

    def _handle_open(self, target: str | None) -> ActionResult:
        if not target:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me what to open.",
            )

        normalized_target = self._normalize_open_target(target)
        pronouns = {"it", "that", "this", "that thing", "this thing", "that one", "this one"}
        if normalized_target in pronouns:
            with self._lock:
                previous = self._last_open_target
            if previous:
                normalized_target = previous
            else:
                return ActionResult(
                    handled=True,
                    executed=False,
                    success=False,
                    message="Tell me what to open.",
                )

        inferred_target = self._infer_open_target_from_phrase(normalized_target)
        if inferred_target:
            normalized_target = inferred_target

        if normalized_target in {"instagram", "insta"}:
            result = self._open_url("https://www.instagram.com")
            if result.success:
                self._remember_open_target("instagram")
            return result
        if normalized_target in {"inbox", "instagram inbox", "dm", "dms", "messages"}:
            result = self._handle_open_inbox()
            if result.success:
                self._remember_open_target("inbox")
            return result

        if normalized_target in self._site_aliases:
            result = self._open_url(self._site_aliases[normalized_target])
            if result.success:
                self._remember_open_target(normalized_target)
            return result

        maybe_url = self._normalize_url(normalized_target)
        if maybe_url:
            result = self._open_url(maybe_url)
            if result.success:
                self._remember_open_target(normalized_target)
            return result

        with self._lock:
            app_command = self._app_aliases.get(normalized_target)
        if app_command:
            result = self._open_app(normalized_target, list(app_command))
            if result.success:
                self._remember_open_target(normalized_target)
            return result

        if normalized_target == "spotify":
            result = self._open_url("https://open.spotify.com")
            if result.success:
                self._remember_open_target("spotify")
            return result

        return ActionResult(
            handled=True,
            executed=False,
            success=False,
            message=f"Unsupported open target: {target}.",
        )

    def suggest_open_target(self, phrase: str) -> str | None:
        normalized = self._normalize_open_target(phrase or "")
        if not normalized:
            return None
        return self._infer_open_target_from_phrase(normalized)

    def suggest_open_candidates(self, phrase: str, limit: int = 3) -> list[str]:
        compact = self._normalize_open_target(phrase or "")
        compact = re.sub(r"[^a-z0-9\s]", " ", compact.lower())
        compact = " ".join(compact.split())
        if not compact:
            return []

        inferred = self._infer_open_target_from_phrase(compact)
        candidates: list[str] = []
        if inferred:
            candidates.append(inferred)

        with self._lock:
            pool = sorted(set(self._site_aliases.keys()) | set(self._app_aliases.keys()))
        if "spotify" not in pool:
            pool.append("spotify")

        scored: list[tuple[float, str]] = []
        compact_joined = compact.replace(" ", "")
        compact_tokens = set(compact.split())
        for name in pool:
            lowered = name.lower().strip()
            if lowered in candidates:
                continue
            name_tokens = set(lowered.split())
            token_overlap = (
                len(compact_tokens & name_tokens) / max(1, len(name_tokens))
            )
            score = max(
                SequenceMatcher(None, compact, lowered).ratio(),
                SequenceMatcher(None, compact_joined, lowered.replace(" ", "")).ratio(),
                token_overlap,
            )
            if score >= 0.42:
                scored.append((score, lowered))
        scored.sort(key=lambda item: item[0], reverse=True)
        for _, name in scored:
            if name not in candidates:
                candidates.append(name)
            if len(candidates) >= max(1, limit):
                break
        return candidates[: max(1, limit)]

    def _remember_open_target(self, normalized_target: str) -> None:
        with self._lock:
            self._last_open_target = normalized_target

    def _infer_open_target_from_phrase(self, phrase: str) -> str | None:
        compact = " ".join((phrase or "").lower().split()).strip()
        if not compact:
            return None
        if compact in self._site_aliases:
            return compact
        with self._lock:
            if compact in self._app_aliases:
                return compact

        hint_map = {
            "facebook": ("facebook", "face book", "meta", "fb", "f logo"),
            "instagram": ("instagram", "insta", "ig"),
            "youtube": ("youtube", "yt", "video app"),
            "gmail": ("gmail", "mail by google"),
            "chatgpt": ("chatgpt", "gpt", "openai chat"),
            "google docs": ("google docs", "docs by google"),
            "safeshare": ("safeshare", "safe share"),
            "codeforces": ("codeforces", "cf"),
            "spotify": ("spotify", "music app"),
        }
        for target, hints in hint_map.items():
            if target not in self._site_aliases and target != "spotify":
                continue
            if any(re.search(rf"\b{re.escape(token)}\b", compact) for token in hints):
                return target

        for name in sorted(self._site_aliases.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(name)}\b", compact):
                return name
        with self._lock:
            app_names = sorted(self._app_aliases.keys(), key=len, reverse=True)
        for name in app_names:
            if re.search(rf"\b{re.escape(name)}\b", compact):
                return name

        with self._lock:
            pool = sorted(set(self._site_aliases.keys()) | set(self._app_aliases.keys()))
        if "spotify" not in pool:
            pool.append("spotify")
        compact_joined = compact.replace(" ", "")
        best_name: str | None = None
        best_score = 0.0
        for name in pool:
            lowered = name.lower().strip()
            score = max(
                SequenceMatcher(None, compact, lowered).ratio(),
                SequenceMatcher(None, compact_joined, lowered.replace(" ", "")).ratio(),
            )
            if score > best_score:
                best_score = score
                best_name = lowered
        if best_name and best_score >= 0.69:
            return best_name
        return None

    def _handle_open_inbox(self) -> ActionResult:
        result = self._open_url("https://www.instagram.com/direct/inbox/")
        if result.success and not self._dry_run:
            return ActionResult(
                handled=result.handled,
                executed=result.executed,
                success=result.success,
                message="I am opening instagram inbox.",
            )
        return result

    def _handle_screen_help(self) -> ActionResult:
        context = self.screen_context()
        title = context.get("window_title", "").strip() or "unknown window"
        clipboard = context.get("clipboard_text", "").strip()
        if clipboard:
            preview = " ".join(clipboard.split())
            if len(preview) > 320:
                preview = preview[:320].rstrip() + "..."
            message = (
                f"Screen context captured. Active window: {title}. "
                f"Clipboard preview: {preview}"
            )
        else:
            message = (
                f"Screen context captured. Active window: {title}. "
                "Clipboard is empty."
            )
        return ActionResult(
            handled=True,
            executed=False,
            success=True,
            message=message,
        )

    def _handle_window_manage(self, query: str | None) -> ActionResult:
        instruction = " ".join((query or "").lower().split())
        if not instruction:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me how to manage the window.",
            )
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would run window command '{instruction}'.",
            )
        if sys.platform != "win32":
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Window manager commands are only implemented for Windows right now.",
            )

        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
        except Exception as exc:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Window command failed: {exc}",
            )

        if hwnd == 0:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="No active window found.",
            )

        try:
            if "minimize" in instruction:
                user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
                return ActionResult(True, True, True, "Minimized active window.")
            if "maximize" in instruction:
                user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
                return ActionResult(True, True, True, "Maximized active window.")
            if "restore" in instruction:
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                return ActionResult(True, True, True, "Restored active window.")
            if "close" in instruction:
                user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
                return ActionResult(True, True, True, "Closed active window.")
            if "snap" in instruction or "move window" in instruction:
                if "right" in instruction:
                    self._press_hotkey_win_arrow(right=True)
                    return ActionResult(True, True, True, "Snapped window to the right.")
                if "left" in instruction:
                    self._press_hotkey_win_arrow(right=False)
                    return ActionResult(True, True, True, "Snapped window to the left.")
            if "window" in instruction and ("left" in instruction or "right" in instruction):
                if "right" in instruction:
                    self._press_hotkey_win_arrow(right=True)
                    return ActionResult(True, True, True, "Snapped window to the right.")
                if "left" in instruction:
                    self._press_hotkey_win_arrow(right=False)
                    return ActionResult(True, True, True, "Snapped window to the left.")
            if "switch window" in instruction or "next window" in instruction or "alt tab" in instruction:
                self._press_alt_tab(previous=False)
                return ActionResult(True, True, True, "Switched to next window.")
            if "previous window" in instruction:
                self._press_alt_tab(previous=True)
                return ActionResult(True, True, True, "Switched to previous window.")
        except Exception as exc:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Window command failed: {exc}",
            )

        return ActionResult(
            handled=True,
            executed=False,
            success=False,
            message="I could not map that window command. Try minimize, maximize, snap left/right, or switch window.",
        )

    def _handle_scroll(self, direction: str, hint: str | None) -> ActionResult:
        steps = self._scroll_steps_from_hint(hint)
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would scroll {direction} by {steps} step(s).",
            )

        # Universal scroll: applies to whatever window/app currently has focus.
        if sys.platform == "win32":
            try:
                user32 = ctypes.windll.user32
                wheel_flag = 0x0800
                notch = 120 if direction == "up" else -120
                repeats = max(1, min(30, steps * 4))
                for _ in range(repeats):
                    user32.mouse_event(wheel_flag, 0, 0, notch, 0)
                    time.sleep(0.01)
                return ActionResult(
                    handled=True,
                    executed=True,
                    success=True,
                    message=f"Scrolled {direction}.",
                )
            except Exception as exc:
                return ActionResult(
                    handled=True,
                    executed=False,
                    success=False,
                    message=f"Scroll failed: {exc}",
                )

        # Non-Windows fallback keeps existing web behavior.
        result = self._web.scroll_inbox(direction=direction, steps=steps)
        return ActionResult(
            handled=True,
            executed=result.success,
            success=result.success,
            message=result.message,
        )

    def _handle_click_target(self, query: str | None) -> ActionResult:
        target = (query or "").strip()
        if not target:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me which name to click.",
            )
        result = self._web.click_chat(target)
        return ActionResult(
            handled=True,
            executed=not self._dry_run and result.success,
            success=result.success,
            message=result.message,
        )

    def _handle_search_web(self, query: str | None) -> ActionResult:
        if not query:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me what to search for.",
            )
        encoded = quote_plus(query)
        return self._open_url(f"https://www.google.com/search?q={encoded}")

    def _handle_search_youtube(self, query: str | None) -> ActionResult:
        if not query:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me what to search on YouTube.",
            )
        encoded = quote_plus(query)
        return self._open_url(f"https://www.youtube.com/results?search_query={encoded}")

    def _handle_play_youtube(self, query: str | None) -> ActionResult:
        if not query:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me what to play on YouTube.",
            )

        cleaned_query = " ".join(query.split()).strip()
        random_queries = (
            "random music mix",
            "chill lofi mix",
            "top hits playlist",
            "relaxing instrumental music",
            "focus music mix",
        )
        if cleaned_query.lower() in {"random", "random song", "a random song"}:
            cleaned_query = random_queries[int(time.time()) % len(random_queries)]
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would play '{cleaned_query}' on YouTube.",
            )

        first_video_url = self._youtube_first_video_url(cleaned_query)
        if first_video_url:
            opened = self._open_url(first_video_url)
            if opened.success:
                return ActionResult(
                    handled=True,
                    executed=opened.executed,
                    success=True,
                    message=f"Playing '{cleaned_query}' on YouTube.",
                )

        encoded = quote_plus(cleaned_query)
        opened = self._open_url(
            f"https://www.youtube.com/results?search_query={encoded}&autoplay=1"
        )
        if opened.success:
            return ActionResult(
                handled=True,
                executed=opened.executed,
                success=True,
                message=f"Opened YouTube search for '{cleaned_query}'.",
            )
        return ActionResult(
            handled=True,
            executed=False,
            success=False,
            message=f"Could not open YouTube for '{cleaned_query}'.",
        )

    def _handle_play_spotify(self, query: str | None) -> ActionResult:
        if not query:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me what to play on Spotify.",
            )
        cleaned_query = " ".join(query.split()).strip()
        random_queries = (
            "today top hits",
            "lofi chill",
            "deep focus",
            "chill vibes",
            "pop mix",
            "indie mix",
        )
        if cleaned_query.lower() in {"random", "random song", "a random song"}:
            cleaned_query = random_queries[int(time.time()) % len(random_queries)]

        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would play '{cleaned_query}' on Spotify.",
            )

        first_track_url = self._spotify_first_track_url(cleaned_query)
        if first_track_url:
            opened = self._open_url(first_track_url)
            if opened.success:
                return ActionResult(
                    handled=True,
                    executed=opened.executed,
                    success=True,
                    message=f"Playing '{cleaned_query}' on Spotify.",
                )

        opened = self._open_url(f"https://open.spotify.com/search/{quote_plus(cleaned_query)}")
        if opened.success:
            return ActionResult(
                handled=True,
                executed=opened.executed,
                success=True,
                message=f"Opened Spotify search for '{cleaned_query}'.",
            )
        return ActionResult(
            handled=True,
            executed=False,
            success=False,
            message=f"Could not open Spotify for '{cleaned_query}'.",
        )

    def _handle_pause_media(self) -> ActionResult:
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message="Dry run: would press Space to pause or resume.",
            )
        if sys.platform != "win32":
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Pause media is only implemented for Windows right now.",
            )
        try:
            user32 = ctypes.windll.user32
            vk_space = 0x20
            key_up_flag = 0x0002
            user32.keybd_event(vk_space, 0, 0, 0)
            user32.keybd_event(vk_space, 0, key_up_flag, 0)
            return ActionResult(
                handled=True,
                executed=True,
                success=True,
                message="Pressed Space to pause or resume.",
            )
        except Exception as exc:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Pause action failed: {exc}",
            )

    def _handle_volume_adjust(self, up: bool, hint: str | None) -> ActionResult:
        direction = "up" if up else "down"
        steps = self._volume_steps_from_hint(hint)
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would adjust volume {direction} by {steps} steps.",
            )
        if sys.platform != "win32":
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Volume control is only implemented for Windows right now.",
            )

        vk_code = 0xAF if up else 0xAE
        user32 = ctypes.windll.user32
        key_up_flag = 0x0002
        for _ in range(steps):
            user32.keybd_event(vk_code, 0, 0, 0)
            user32.keybd_event(vk_code, 0, key_up_flag, 0)
            time.sleep(0.02)

        return ActionResult(
            handled=True,
            executed=True,
            success=True,
            message=f"Adjusted volume {direction}.",
        )

    def _handle_volume_set(self, query: str | None) -> ActionResult:
        if query is None or not query.isdigit():
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me the target volume percent, for example 40 percent.",
            )
        percent = max(0, min(100, int(query)))
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would set volume to {percent}%.",
            )

        endpoint = self._get_windows_audio_endpoint()
        if endpoint is None:
            if sys.platform == "win32":
                self._set_volume_percent_fallback(percent)
                return ActionResult(
                    handled=True,
                    executed=True,
                    success=True,
                    message=f"Set volume to around {percent}% (fallback).",
                )
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Exact volume set needs pycaw/comtypes. Install and restart.",
            )
        try:
            endpoint.SetMasterVolumeLevelScalar(float(percent) / 100.0, None)
        except Exception as exc:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Failed setting volume: {exc}",
            )
        return ActionResult(
            handled=True,
            executed=True,
            success=True,
            message=f"Set volume to {percent}%.",
        )

    @staticmethod
    def _set_volume_percent_fallback(percent: int) -> None:
        if sys.platform != "win32":
            return
        user32 = ctypes.windll.user32
        key_up_flag = 0x0002
        vk_volume_up = 0xAF
        vk_volume_down = 0xAE

        def press(vk_code: int) -> None:
            user32.keybd_event(vk_code, 0, 0, 0)
            user32.keybd_event(vk_code, 0, key_up_flag, 0)
            time.sleep(0.01)

        # Reset to max and step down; coarse but reliable when pycaw is unavailable.
        for _ in range(60):
            press(vk_volume_up)
        steps_down = int(round((100 - max(0, min(100, percent))) / 2))
        for _ in range(max(0, steps_down)):
            press(vk_volume_down)

    def _handle_volume_mute(self, mute: bool) -> ActionResult:
        if self._dry_run:
            mode = "mute" if mute else "unmute"
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would {mode} volume.",
            )
        endpoint = self._get_windows_audio_endpoint()
        if endpoint is None:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Mute/unmute needs pycaw/comtypes. Install and restart.",
            )
        try:
            endpoint.SetMute(1 if mute else 0, None)
        except Exception as exc:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Failed changing mute state: {exc}",
            )
        return ActionResult(
            handled=True,
            executed=True,
            success=True,
            message="Muted volume." if mute else "Unmuted volume.",
        )

    def _handle_type_text(self, text: str | None) -> ActionResult:
        if not text:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me what to type.",
            )
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would type: {text}",
            )
        if sys.platform != "win32":
            # Best-effort non-Windows fallback for active Instagram automation.
            if self._web.is_instagram_active():
                result = self._web.type_message(text)
                return ActionResult(
                    handled=True,
                    executed=result.success,
                    success=result.success,
                    message=result.message,
                )
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Typing automation is only implemented for Windows right now.",
            )

        escaped = self._escape_sendkeys_text(text)
        script = (
            "$ErrorActionPreference='Stop';"
            "Add-Type -AssemblyName System.Windows.Forms;"
            f"[System.Windows.Forms.SendKeys]::SendWait('{escaped}')"
        )
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            error_text = (completed.stderr or completed.stdout or "").strip()
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Typing failed: {error_text or 'unknown error'}",
            )
        return ActionResult(
            handled=True,
            executed=True,
            success=True,
            message="Typed text in the active window.",
        )

    def _handle_paste_text(self, text: str | None) -> ActionResult:
        if not text:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Tell me what to paste.",
            )
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message="Dry run: would paste generated text.",
            )
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        return self._send_keys_script(
            script=(
                "$original='';"
                "try {$original = Get-Clipboard -Raw} catch {$original=''};"
                f"$encoded='{encoded}';"
                "$bytes=[Convert]::FromBase64String($encoded);"
                "$newText=[System.Text.Encoding]::UTF8.GetString($bytes);"
                "Set-Clipboard -Value $newText;"
                "Start-Sleep -Milliseconds 40;"
                "[System.Windows.Forms.SendKeys]::SendWait('^v');"
                "Start-Sleep -Milliseconds 40;"
                "try { Set-Clipboard -Value $original } catch {};"
            ),
            success_message="Pasted text in the active window.",
        )

    def _handle_backspace(self, query: str | None) -> ActionResult:
        count = 1
        if query and query.isdigit():
            count = max(1, min(200, int(query)))
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would press backspace {count} time(s).",
            )
        return self._send_keys_script(
            script=f"for($i=0;$i -lt {count};$i++){{[System.Windows.Forms.SendKeys]::SendWait('{{BACKSPACE}}')}}",
            success_message=f"Pressed backspace {count} time(s).",
        )

    def _handle_undo(self, query: str | None) -> ActionResult:
        steps = 1
        if query and query.isdigit():
            steps = max(1, min(50, int(query)))
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would undo {steps} step(s).",
            )
        return self._send_keys_script(
            script=f"for($i=0;$i -lt {steps};$i++){{[System.Windows.Forms.SendKeys]::SendWait('^z')}}",
            success_message=f"Undo {steps} step(s).",
        )

    def _handle_delete_word(self, query: str | None) -> ActionResult:
        word = (query or "").strip()
        sentence_tokens = {
            "__last_sentence__",
            "last sentence",
            "sentence",
            "the sentence",
            "last paragraph",
            "last line",
        }
        if word.lower() in sentence_tokens:
            return self._handle_delete_last_sentence()
        if self._dry_run:
            if word:
                return ActionResult(
                    handled=True,
                    executed=False,
                    success=True,
                    message=f"Dry run: would try deleting the word '{word}'.",
                )
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message="Dry run: would delete last word.",
            )
        if not word:
            return self._send_keys_script(
                script="[System.Windows.Forms.SendKeys]::SendWait('^{BACKSPACE}')",
                success_message="Deleted last word.",
            )
        # Best-effort generic strategy:
        # select all text, copy, remove one match in clipboard, and paste back.
        escaped_regex_word = re.escape(word).replace("'", "''")
        return self._send_keys_script(
            script=(
                "$original='';"
                "try {$original = Get-Clipboard -Raw} catch {$original=''};"
                "[System.Windows.Forms.SendKeys]::SendWait('^a');"
                "Start-Sleep -Milliseconds 120;"
                "[System.Windows.Forms.SendKeys]::SendWait('^c');"
                "Start-Sleep -Milliseconds 120;"
                "$text = Get-Clipboard -Raw;"
                "if($null -eq $text){$text=''};"
                f"$pattern = '(?i)\\b{escaped_regex_word}\\b';"
                "$newText = [regex]::Replace($text, $pattern, '', 1);"
                "$newText = [regex]::Replace($newText, '\\s{2,}', ' ');"
                "$newText = [regex]::Replace($newText, '\\s+([,.;:!?])', '$1');"
                "Set-Clipboard -Value $newText;"
                "Start-Sleep -Milliseconds 40;"
                "[System.Windows.Forms.SendKeys]::SendWait('^v');"
                "Start-Sleep -Milliseconds 40;"
                "Set-Clipboard -Value $original;"
            ),
            success_message=f"Tried deleting the word '{word}' from the active text.",
        )

    def _handle_delete_last_sentence(self) -> ActionResult:
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message="Dry run: would delete the last sentence.",
            )
        # Best-effort generic strategy: capture full editable content, drop the
        # last sentence-like segment, then paste back.
        return self._send_keys_script(
            script=(
                "$original='';"
                "try {$original = Get-Clipboard -Raw} catch {$original=''};"
                "[System.Windows.Forms.SendKeys]::SendWait('^a');"
                "Start-Sleep -Milliseconds 120;"
                "[System.Windows.Forms.SendKeys]::SendWait('^c');"
                "Start-Sleep -Milliseconds 120;"
                "$text = Get-Clipboard -Raw;"
                "if($null -eq $text){$text=''};"
                "$newText = [regex]::Replace("
                "$text,"
                "'(?s)(.*?)([^.!?\\r\\n]*[.!?](?:\\s|$)\\s*)$',"
                "'$1'"
                ");"
                "if($newText -eq $text){"
                "  $newText = [regex]::Replace($text, '(?s)(.*?)([^\\r\\n]+)$', '$1');"
                "}"
                "Set-Clipboard -Value $newText;"
                "Start-Sleep -Milliseconds 40;"
                "[System.Windows.Forms.SendKeys]::SendWait('^v');"
                "Start-Sleep -Milliseconds 40;"
                "Set-Clipboard -Value $original;"
            ),
            success_message="Deleted last sentence.",
        )

    def _handle_send(self) -> ActionResult:
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message="Dry run: would press Enter to send.",
            )
        if sys.platform != "win32":
            if self._web.is_instagram_active():
                result = self._web.send_message()
                return ActionResult(
                    handled=True,
                    executed=result.success,
                    success=result.success,
                    message=result.message,
                )
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Send automation is only implemented for Windows right now.",
            )
        return self._send_keys_script(
            script="[System.Windows.Forms.SendKeys]::SendWait('{ENTER}')",
            success_message="Pressed Enter to send.",
        )

    def _handle_clear_everything(self) -> ActionResult:
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message="Dry run: would press Control+C and Delete.",
            )
        return self._send_keys_script(
            script=(
                "[System.Windows.Forms.SendKeys]::SendWait('^c');"
                "Start-Sleep -Milliseconds 80;"
                "[System.Windows.Forms.SendKeys]::SendWait('{DELETE}')"
            ),
            success_message="Pressed Control+C then Delete.",
        )

    def _open_app(self, app_alias: str, command: list[str]) -> ActionResult:
        clean_parts = list(self._sanitize_command(command))
        if not clean_parts:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Cannot open {app_alias}: empty command.",
            )

        executable = clean_parts[0]
        args = clean_parts[1:]

        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would open {app_alias}.",
            )

        if sys.platform == "win32":
            path_obj = Path(executable)
            if executable.lower().endswith(".lnk") or path_obj.is_dir():
                try:
                    os.startfile(executable)
                except OSError as exc:
                    return ActionResult(
                        handled=True,
                        executed=False,
                        success=False,
                        message=f"Cannot open {app_alias}: {exc}.",
                    )
                return ActionResult(
                    handled=True,
                    executed=True,
                    success=True,
                    message=f"I am opening {app_alias}.",
                )

        try:
            subprocess.Popen([executable, *args], shell=False)
        except FileNotFoundError:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Cannot open {app_alias}: file not found ({executable}).",
            )
        except PermissionError:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=(
                    f"Cannot open {app_alias}: access denied. "
                    "Use a full .exe path or a valid .lnk shortcut."
                ),
            )
        except OSError as exc:
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Cannot open {app_alias}: {exc}.",
            )

        return ActionResult(
            handled=True,
            executed=True,
            success=True,
            message=f"I am opening {app_alias}.",
        )

    def _open_url(self, url: str) -> ActionResult:
        if not self._is_safe_url(url):
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Blocked unsafe URL: {url}.",
            )
        if self._dry_run:
            return ActionResult(
                handled=True,
                executed=False,
                success=True,
                message=f"Dry run: would open {url}.",
            )
        webbrowser.open(url, new=2)
        parsed = urlparse(url)
        host = (parsed.netloc or url).lower().strip()
        host = host.replace("www.", "")
        return ActionResult(
            handled=True,
            executed=True,
            success=True,
            message=f"I am opening {host}.",
        )

    def _send_keys_script(self, script: str, success_message: str) -> ActionResult:
        if sys.platform != "win32":
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message="Keyboard automation is only implemented for Windows right now.",
            )
        completed = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "$ErrorActionPreference='Stop';"
                    "Add-Type -AssemblyName System.Windows.Forms;"
                    f"{script}"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            error_text = (completed.stderr or completed.stdout or "").strip()
            return ActionResult(
                handled=True,
                executed=False,
                success=False,
                message=f"Keyboard action failed: {error_text or 'unknown error'}",
            )
        return ActionResult(
            handled=True,
            executed=True,
            success=True,
            message=success_message,
        )

    @staticmethod
    def _youtube_first_video_url(query: str) -> str | None:
        html = ActionExecutor._fetch_url_html(
            "https://www.youtube.com/results?"
            f"search_query={quote_plus(query)}"
        )
        if not html:
            return None
        candidates = ActionExecutor._parse_youtube_candidates_from_html(html, limit=1)
        if not candidates:
            return None
        video_id = candidates[0][0]
        return f"https://www.youtube.com/watch?v={video_id}&autoplay=1"

    @staticmethod
    def _spotify_first_track_url(query: str) -> str | None:
        html = ActionExecutor._fetch_url_html(
            f"https://open.spotify.com/search/{quote_plus(query)}"
        )
        if not html:
            return None
        match = re.search(r'"/track/([A-Za-z0-9]{22})"', html)
        if not match:
            return None
        return f"https://open.spotify.com/track/{match.group(1)}"

    @staticmethod
    def _fetch_url_html(url: str) -> str | None:
        request = Request(
            url,
            method="GET",
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.0.0 Safari/537.36"
                )
            },
        )
        try:
            with urlopen(request, timeout=8.0) as response:
                return response.read().decode("utf-8", errors="ignore")
        except (URLError, TimeoutError, OSError):
            return None

    @staticmethod
    def _parse_youtube_candidates_from_html(
        html: str, limit: int = 5
    ) -> list[tuple[str, str]]:
        matches = re.finditer(
            r'"videoId":"([A-Za-z0-9_-]{11})".{0,600}?"title":\{"runs":\[\{"text":"(.*?)"',
            html,
            flags=re.DOTALL,
        )
        results: list[tuple[str, str]] = []
        seen: set[str] = set()
        for match in matches:
            video_id = match.group(1)
            if video_id in seen:
                continue
            seen.add(video_id)
            title = (
                match.group(2)
                .replace("\\u0026", "&")
                .replace("\\\"", '"')
                .replace("\\/", "/")
            )
            title = re.sub(r"\s+", " ", title).strip()
            if not title:
                title = f"Video {len(results) + 1}"
            results.append((video_id, title))
            if len(results) >= max(1, limit):
                break
        return results

    @staticmethod
    def _get_windows_audio_endpoint():
        if sys.platform != "win32":
            return None
        try:
            from ctypes import POINTER, cast
            from comtypes import CLSCTX_ALL  # type: ignore
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore
        except Exception:
            return None
        try:
            device = AudioUtilities.GetSpeakers()
            interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            return cast(interface, POINTER(IAudioEndpointVolume))
        except Exception:
            return None

    @staticmethod
    def _normalize_url(target: str) -> str | None:
        trimmed = target.strip().strip(".,;:!?")
        if trimmed.startswith("http://") or trimmed.startswith("https://"):
            parsed = urlparse(trimmed)
            if not parsed.netloc or parsed.netloc.endswith("."):
                return None
            return trimmed
        if " " in trimmed:
            return None
        if "." not in trimmed:
            return None
        if trimmed.endswith("."):
            return None
        candidate = f"https://{trimmed}"
        parsed = urlparse(candidate)
        if not parsed.netloc or parsed.netloc.endswith("."):
            return None
        return candidate

    @staticmethod
    def _is_safe_url(url: str) -> bool:
        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    @staticmethod
    def _volume_steps_from_hint(hint: str | None) -> int:
        if not hint:
            return 4
        text = hint.lower()
        if "little" in text or "slight" in text or "a bit" in text:
            return 2
        if "max" in text or "full" in text:
            return 12
        return 4

    @staticmethod
    def _scroll_steps_from_hint(hint: str | None) -> int:
        if not hint:
            return 1
        text = hint.lower()
        match = re.search(r"\b(\d{1,2})\b", text)
        if match:
            return max(1, min(8, int(match.group(1))))
        if "little" in text or "a bit" in text:
            return 1
        if "more" in text or "fast" in text:
            return 3
        return 2

    @staticmethod
    def _escape_sendkeys_text(text: str) -> str:
        escaped = text.replace("'", "''")
        escaped = escaped.replace("\r\n", "\n").replace("\r", "\n")
        mapping = {
            "{": "{{}",
            "}": "{}}",
            "+": "{+}",
            "^": "{^}",
            "%": "{%}",
            "~": "{~}",
            "(": "{(}",
            ")": "{)}",
            "[": "{[}",
            "]": "{]}",
        }
        for old, new in mapping.items():
            escaped = escaped.replace(old, new)
        # Use Shift+Enter for line breaks so multi-line typing does not send messages.
        escaped = escaped.replace("\n", "+{ENTER}")
        return escaped

    @staticmethod
    def _press_hotkey_win_arrow(right: bool) -> None:
        user32 = ctypes.windll.user32
        key_up_flag = 0x0002
        vk_lwin = 0x5B
        vk_arrow = 0x27 if right else 0x25
        user32.keybd_event(vk_lwin, 0, 0, 0)
        user32.keybd_event(vk_arrow, 0, 0, 0)
        user32.keybd_event(vk_arrow, 0, key_up_flag, 0)
        user32.keybd_event(vk_lwin, 0, key_up_flag, 0)

    @staticmethod
    def _press_alt_tab(previous: bool = False) -> None:
        user32 = ctypes.windll.user32
        key_up_flag = 0x0002
        vk_alt = 0x12
        vk_tab = 0x09
        vk_shift = 0x10
        user32.keybd_event(vk_alt, 0, 0, 0)
        if previous:
            user32.keybd_event(vk_shift, 0, 0, 0)
        user32.keybd_event(vk_tab, 0, 0, 0)
        user32.keybd_event(vk_tab, 0, key_up_flag, 0)
        if previous:
            user32.keybd_event(vk_shift, 0, key_up_flag, 0)
        user32.keybd_event(vk_alt, 0, key_up_flag, 0)

    @staticmethod
    def _get_active_window_title() -> str:
        if sys.platform != "win32":
            return ""
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if hwnd == 0:
                return ""
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return ""
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            return str(buffer.value or "").strip()
        except Exception:
            return ""

    @staticmethod
    def _get_clipboard_text() -> str:
        if sys.platform != "win32":
            return ""
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            return ""
        return (completed.stdout or "").strip()

    @staticmethod
    def _sanitize_command(command: list[str] | tuple[str, ...]) -> tuple[str, ...]:
        parts: list[str] = []
        for raw in command:
            token = raw.strip()
            if not token:
                continue
            token = token.strip('"').strip("'")
            if token:
                parts.append(token)
        return tuple(parts)

    @staticmethod
    def _normalize_open_target(target: str) -> str:
        normalized = " ".join(target.strip().lower().split())
        normalized = normalized.strip(".,;:!?")
        if normalized.startswith("the "):
            normalized = normalized[4:].strip()
        fillers = (
            " at first",
            " first",
            " now",
            " please",
        )
        for suffix in fillers:
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)].strip()
                break
        normalized = normalized.strip(".,;:!?")

        aliases = {
            "instragram": "instagram",
            "instgram": "instagram",
            "instagram app": "instagram",
            "you tube": "youtube",
            "you do": "youtube",
            "u tube": "youtube",
            "face book": "facebook",
            "g mail": "gmail",
            "google doc": "google docs",
            "google document": "google docs",
            "google documents": "google docs",
            "safe share": "safeshare",
            "safe share app": "safeshare",
            "code forces": "codeforces",
            "good forces": "codeforces",
            "chat gpt": "chatgpt",
            "child gpt": "chatgpt",
            "chatgbt": "chatgpt",
            "vscode": "vs code",
            "visual studio code": "vs code",
            "vs scored": "vs code",
            "vs good": "vs code",
        }
        return aliases.get(normalized, normalized)
