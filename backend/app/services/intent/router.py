from dataclasses import dataclass
import re

from app.models import IntentType


@dataclass
class ParsedIntent:
    raw_text: str
    normalized_text: str
    intent: IntentType
    target: str | None = None
    query: str | None = None


class IntentRouter:
    def __init__(self, wake_word: str) -> None:
        self._wake_word = wake_word.strip().lower()

    def parse(self, text: str) -> ParsedIntent:
        normalized = self._normalize(text)
        normalized = self._normalize_stt_noise(normalized)

        if self._is_sleep(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SLEEP,
            )

        if self._is_wake(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.WAKE,
            )

        if self._is_time_query(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.TIME_QUERY,
            )

        if self._is_emotion_check(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.EMOTION_CHECK,
                query=normalized,
            )

        weather_query = self._extract_weather_query(normalized)
        if weather_query:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.WEATHER_QUERY,
                query=weather_query,
            )

        if self._is_screen_help(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SCREEN_HELP,
                query=normalized,
            )

        if self._is_alarm_stop(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.ALARM_STOP,
            )

        if self._is_alarm_cancel(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.ALARM_CANCEL,
            )

        alarm_request = self._extract_alarm_set(normalized)
        if alarm_request:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.ALARM_SET,
                query=alarm_request,
            )

        reminder_request = self._extract_reminder_set(normalized)
        if reminder_request:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.REMINDER_SET,
                query=reminder_request,
            )

        reminder_cancel = self._extract_reminder_cancel(normalized)
        if reminder_cancel is not None:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.REMINDER_CANCEL,
                query=reminder_cancel,
            )

        if self._is_reminder_list(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.REMINDER_LIST,
            )

        skill_generate = self._extract_skill_generate(normalized)
        if skill_generate:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SKILL_GENERATE,
                query=skill_generate,
            )

        skill_install = self._extract_skill_install(normalized)
        if skill_install:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SKILL_INSTALL,
                query=skill_install,
            )

        if self._is_skill_list(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SKILL_LIST,
            )

        skill_remove = self._extract_skill_remove(normalized)
        if skill_remove:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SKILL_REMOVE,
                query=skill_remove,
            )

        if self._is_skill_reload(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SKILL_RELOAD,
            )

        reply_style = self._extract_reply_style(normalized)
        if reply_style:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.REPLY_STYLE_SET,
                query=reply_style,
            )

        correction_add = self._extract_correction_add(normalized)
        if correction_add:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.CORRECTION_ADD,
                query=correction_add,
            )

        correction_remove = self._extract_correction_remove(normalized)
        if correction_remove:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.CORRECTION_REMOVE,
                query=correction_remove,
            )

        if self._is_correction_list(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.CORRECTION_LIST,
            )

        todo_add = self._extract_todo_add(normalized)
        if todo_add:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.TODO_ADD,
                query=todo_add,
            )

        if self._is_todo_list(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.TODO_LIST,
            )

        todo_done = self._extract_todo_done(normalized)
        if todo_done:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.TODO_DONE,
                query=todo_done,
            )

        todo_remove = self._extract_todo_remove(normalized)
        if todo_remove:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.TODO_REMOVE,
                query=todo_remove,
            )

        todo_clear = self._extract_todo_clear(normalized)
        if todo_clear:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.TODO_CLEAR,
                query=todo_clear,
            )

        email_request = self._extract_email_send(normalized)
        if email_request:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.EMAIL_SEND,
                query=email_request,
            )

        if self._is_stop_writing(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.STOP_WRITING,
            )

        if self._is_continue(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.CONTINUE,
            )

        if self._is_pause_media(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.PAUSE_MEDIA,
            )

        backspace_count = self._extract_backspace_count(normalized)
        if backspace_count is not None:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.BACKSPACE,
                query=str(backspace_count),
            )

        if self._is_send(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SEND,
            )

        if self._is_clear_everything(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.CLEAR_EVERYTHING,
            )

        delete_sentence = self._extract_delete_sentence(normalized)
        if delete_sentence is not None:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.DELETE_WORD,
                query=delete_sentence,
            )

        if self._is_undo(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.UNDO,
                query="1",
            )

        delete_word = self._extract_delete_word(normalized)
        if delete_word is not None:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.DELETE_WORD,
                query=delete_word,
            )

        memory_save = self._extract_memory_save(normalized)
        if memory_save:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.MEMORY_SAVE,
                query=memory_save,
            )

        memory_forget = self._extract_memory_forget(normalized)
        if memory_forget is not None:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.MEMORY_FORGET,
                query=memory_forget,
            )

        memory_recall = self._extract_memory_recall(normalized)
        if memory_recall is not None:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.MEMORY_RECALL,
                query=memory_recall,
            )

        if self._is_gesture_on(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.GESTURE_ON,
            )

        if self._is_gesture_off(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.GESTURE_OFF,
            )

        if self._is_open_inbox(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.OPEN_INBOX,
            )

        window_manage = self._extract_window_manage(normalized)
        if window_manage:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.WINDOW_MANAGE,
                query=window_manage,
            )

        if self._is_scroll_up(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SCROLL_UP,
                query=normalized,
            )

        if self._is_scroll_down(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SCROLL_DOWN,
                query=normalized,
            )

        click_target = self._extract_click_target(normalized)
        if click_target:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.CLICK_TARGET,
                query=click_target,
            )

        if self._is_volume_up(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.VOLUME_UP,
                query=normalized,
            )

        if self._is_volume_down(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.VOLUME_DOWN,
                query=normalized,
            )

        volume_set = self._extract_volume_set(normalized)
        if volume_set is not None:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.VOLUME_SET,
                query=str(volume_set),
            )

        if self._is_volume_mute(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.VOLUME_MUTE,
            )

        if self._is_volume_unmute(normalized):
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.VOLUME_UNMUTE,
            )

        write_request = self._extract_write_request(normalized)
        if write_request:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.WRITE_REQUEST,
                query=write_request,
            )

        type_text = self._extract_type_text(normalized)
        if type_text:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.TYPE_TEXT,
                query=type_text,
            )

        open_target = self._extract_open_target(normalized)
        if open_target is not None:
            play_spotify_query = self._extract_play_spotify_query(normalized)
            if play_spotify_query:
                return ParsedIntent(
                    raw_text=text,
                    normalized_text=normalized,
                    intent=IntentType.PLAY_SPOTIFY,
                    query=play_spotify_query,
                )
            play_query = self._extract_play_query_from_open(normalized)
            if play_query:
                return ParsedIntent(
                    raw_text=text,
                    normalized_text=normalized,
                    intent=IntentType.PLAY_YOUTUBE,
                    query=play_query,
                )
            target = open_target.strip()
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.OPEN,
                target=target or None,
            )

        play_query = self._extract_play_query(normalized)
        if play_query:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.PLAY_YOUTUBE,
                query=play_query,
            )

        play_spotify_query = self._extract_play_spotify_query(normalized)
        if play_spotify_query:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.PLAY_SPOTIFY,
                query=play_spotify_query,
            )

        natural_youtube_query = self._extract_natural_youtube_play_query(normalized)
        if natural_youtube_query:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.PLAY_YOUTUBE,
                query=natural_youtube_query,
            )

        youtube_query = self._extract_prefixed_query(normalized, "search youtube for ")
        if youtube_query is None:
            youtube_query = self._extract_prefixed_query(normalized, "search youtube ")
        if youtube_query:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SEARCH_YOUTUBE,
                query=youtube_query,
            )

        web_query = self._extract_web_search_query(normalized)
        if web_query:
            return ParsedIntent(
                raw_text=text,
                normalized_text=normalized,
                intent=IntentType.SEARCH_WEB,
                query=web_query,
            )

        return ParsedIntent(
            raw_text=text,
            normalized_text=normalized,
            intent=IntentType.UNKNOWN,
        )

    def _normalize(self, text: str) -> str:
        normalized = " ".join(text.strip().lower().split())
        wake_prefix = f"{self._wake_word} "
        wake_with_comma = f"{self._wake_word}, "

        if normalized.startswith(wake_with_comma):
            return normalized[len(wake_with_comma) :].strip()
        if normalized.startswith(wake_prefix):
            return normalized[len(wake_prefix) :].strip()
        if normalized == self._wake_word:
            return ""
        return normalized

    @staticmethod
    def _normalize_stt_noise(text: str) -> str:
        if not text:
            return text
        corrected = text
        corrections = {
            "wrrtting": "writing",
            "writting": "writing",
            "writhg": "write",
            "writh": "write",
            "wriht": "write",
            "wrignt": "write",
            "waasy": "essay",
            "eassy": "essay",
            "v s code": "vs code",
            "you tube": "youtube",
            "face book": "facebook",
            "sportify": "spotify",
            "spotfy": "spotify",
            "spoti fy": "spotify",
            "code forces": "codeforces",
            "good forces": "codeforces",
            "chat gpt": "chatgpt",
            "child gpt": "chatgpt",
            "safe share": "safeshare",
            "google doc": "google docs",
            "google document": "google docs",
            "minues": "minutes",
            "minuts": "minutes",
            "mins": "minutes",
            "set in the alarm": "set alarm",
            "sit in the alarm": "set alarm",
            "sit an alarm": "set alarm",
            "sit alarm": "set alarm",
            "set the alaram": "set the alarm",
            "alaram": "alarm",
            "alerm": "alarm",
            "cencle": "cancel",
            "cencel": "cancel",
            "sec": "second",
            "secs": "seconds",
            "where do i leave": "where do i live",
            "where i leave": "where i live",
            "werither": "weather",
            "weither": "weather",
            "wheather": "weather",
            "whether": "weather",
            "hows": "how is",
            "what s": "what is",
            "eail": "email",
            "emial": "email",
            "emale": "email",
            "g mail": "gmail",
        }
        for wrong, right in corrections.items():
            corrected = re.sub(
                rf"\b{re.escape(wrong)}\b",
                right,
                corrected,
                flags=re.IGNORECASE,
            )
        corrected = " ".join(corrected.split())
        for prefix in (
            "then ",
            "okay ",
            "ok ",
            "please ",
            "just ",
            "can you ",
            "could you ",
            "would you ",
            "yes ",
            "yes, ",
            "uh ",
            "um ",
        ):
            if corrected.startswith(prefix):
                corrected = corrected[len(prefix) :].strip()
                break
        return " ".join(corrected.split())

    @staticmethod
    def _extract_prefixed_query(text: str, prefix: str) -> str | None:
        if not text.startswith(prefix):
            return None
        query = text[len(prefix) :].strip()
        return query or None

    @staticmethod
    def _extract_web_search_query(text: str) -> str | None:
        patterns = (
            r"^search[\s,]+google[\s,]+for[\s,]+(?P<v>.+)$",
            r"^search[\s,]+for[\s,]+(?P<v>.+)$",
            r"^search[\s,]+(?P<v>.+?)\s+on\s+google\b",
            r"^google[\s,]+search[\s,]+for[\s,]+(?P<v>.+)$",
            r"^google[\s,]+search[\s,]+(?P<v>.+)$",
            r"^search[\s,]+(?P<v>.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            payload = (match.group("v") or "").strip(" ,.")
            if not payload:
                continue
            payload = re.sub(r"\s+on\s+google$", "", payload, flags=re.IGNORECASE).strip(" ,.")
            if payload:
                return payload
        return None

    @staticmethod
    def _extract_open_target(text: str) -> str | None:
        if not text:
            return None
        # Accept natural variants:
        # "open spotify", "open, spotify", "please open spotify", "just open spotify".
        match = re.match(
            r"^(?:please\s+|just\s+)?open[\s,]+(?P<v>.+)$",
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        payload = (match.group("v") or "").strip()
        return payload or None

    @staticmethod
    def _extract_play_query(text: str) -> str | None:
        if "spotify" in text:
            return None
        # play <query> on youtube
        play_match = re.match(r"^play[\s,]+(.+)$", text)
        if play_match:
            payload_all = play_match.group(1).strip()
            for marker in (" on youtube", " in youtube", " youtube"):
                if marker in payload_all:
                    payload = payload_all.split(marker, 1)[0].strip(" ,.")
                    return payload or None

        # play <query> (default to YouTube for music commands)
        if play_match:
            payload = play_match.group(1).strip(" ,.")
            return payload or None

        # youtube play <query>
        yt_match = re.match(r"^youtube[\s,]+play[\s,]+(.+)$", text)
        if yt_match:
            payload = yt_match.group(1).strip(" ,.")
            return payload or None

        return None

    @staticmethod
    def _extract_play_query_from_open(text: str) -> str | None:
        # open youtube and play <query>
        patterns = (
            r"^open youtube and play[\s,]+(.+)$",
            r"^open youtube app and play[\s,]+(.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, text)
            if match:
                payload = match.group(1).strip(" ,.")
                return payload or None
        return None

    @staticmethod
    def _extract_play_spotify_query(text: str) -> str | None:
        patterns = (
            r"^open spotify and play[\s,]+(.+)$",
            r"^open spotify app and play[\s,]+(.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, text)
            if match:
                payload = match.group(1).strip(" ,.")
                return payload or None

        play_match = re.match(r"^play[\s,]+(.+)$", text)
        for marker in (" on spotify", " in spotify", " spotify"):
            if play_match and marker in play_match.group(1):
                payload = play_match.group(1).split(marker, 1)[0].strip(" ,.")
                return payload or None

        sp_match = re.match(r"^spotify[\s,]+play[\s,]+(.+)$", text)
        if sp_match:
            payload = sp_match.group(1).strip(" ,.")
            return payload or None

        if text in {"play random song on spotify", "play a random song on spotify"}:
            return "random song"

        return None

    @staticmethod
    def _extract_natural_youtube_play_query(text: str) -> str | None:
        patterns = (
            r"\b(?:find|show me|get me|look for|play)\s+(?P<v>.+?)\s+on\s+youtube\b",
            r"\b(?:i would like you to|i want you to|can you|could you|please)\s+"
            r"(?:find|show me|get me|look for|play)\s+(?P<v>.+?)\s+on\s+youtube\b",
            r"\bon youtube\s+(?:play|find|show)\s+(?P<v>.+)$",
        )
        for pattern in patterns:
            match = re.search(pattern, text)
            if not match:
                continue
            payload = (match.group("v") or "").strip(" ,.")
            if not payload:
                continue
            payload = re.sub(
                r"\b(?:so that|so i can|for me)\b.*$",
                "",
                payload,
                flags=re.IGNORECASE,
            ).strip(" ,.")
            generic_terms = {"something", "anything", "something else", "anything else"}
            if payload.lower() in generic_terms and "funny" in text.lower():
                payload = "funny videos"
            elif payload.lower() in generic_terms:
                payload = "popular videos"
            if payload:
                return payload
        return None

    @staticmethod
    def _is_open_inbox(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        phrases = {
            "open inbox",
            "open the inbox",
            "open instagram inbox",
            "open dm",
            "open dms",
            "open messages",
            "open instagram messages",
            "go to inbox",
            "go inbox",
        }
        return compact in phrases

    @staticmethod
    def _is_scroll_down(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return bool(
            re.search(
                r"\b(scroll|swipe)\s+down\b",
                compact,
            )
        )

    @staticmethod
    def _is_scroll_up(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return bool(
            re.search(
                r"\b(scroll|swipe)\s+up\b",
                compact,
            )
        )

    @staticmethod
    def _extract_click_target(text: str) -> str | None:
        patterns = (
            r"^(?:click|tap)\s+(?:on\s+)?(?P<v>.+)$",
            r"^(?:open chat with|select chat)\s+(?P<v>.+)$",
            r"^(?:click chat|tap chat)\s+(?P<v>.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            payload = (match.group("v") or "").strip(" ,.")
            if not payload:
                continue
            if payload in {"inbox", "messages", "dm", "dms"}:
                continue
            return payload
        return None

    @staticmethod
    def _is_gesture_on(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {
            "turn on gesture control",
            "turn gesture control on",
            "gesture control on",
            "gesture on",
            "enable gesture control",
            "start gesture control",
            "start gesture mode",
            "enable gesture mode",
        }:
            return True
        return bool(
            re.search(
                r"\b(turn on|enable|start)\s+(?:the\s+)?gesture(?:\s+control|\s+mode)?\b",
                compact,
            )
            or re.search(
                r"\bgesture(?:\s+control|\s+mode)?\s+on\b",
                compact,
            )
        )

    @staticmethod
    def _is_gesture_off(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {
            "turn off gesture control",
            "turn gesture control off",
            "gesture control off",
            "gesture off",
            "disable gesture control",
            "stop gesture control",
            "stop gesture mode",
            "disable gesture mode",
        }:
            return True
        return bool(
            re.search(
                r"\b(turn off|disable|stop)\s+(?:the\s+)?gesture(?:\s+control|\s+mode)?\b",
                compact,
            )
            or re.search(
                r"\bgesture(?:\s+control|\s+mode)?\s+off\b",
                compact,
            )
        )

    @staticmethod
    def _extract_type_text(text: str) -> str | None:
        match = re.match(r"^(?:type(?: this)?)\s*[,:\-]?\s+(?P<v>.+)$", text)
        if match:
            payload = (match.group("v") or "").strip()
            return payload or None
        return None

    @staticmethod
    def _extract_write_request(text: str) -> str | None:
        direct_match = re.match(
            r"^(?:write(?: this)?|writ|writh|writhg|draft|compose)\s*[,:\-]?\s+(?P<v>.+)$",
            text,
        )
        if direct_match:
            payload = (direct_match.group("v") or "").strip()
            return payload or None

        # STT often hears "write" as "right/rite/wright".
        fuzzy_match = re.match(
            r"^(?:right(?: this)?|rite|wright|riht)\s*[,:\-]?\s+(?P<v>.+)$",
            text,
        )
        if fuzzy_match:
            payload = (fuzzy_match.group("v") or "").strip()
            if not payload:
                return None
            normalized_payload = payload
            if normalized_payload.startswith("as "):
                normalized_payload = "a " + normalized_payload[3:]
            writing_markers = (
                "code",
                "python",
                "javascript",
                "java",
                "function",
                "script",
                "essay",
                "paragraph",
                "email",
                "letter",
                "poem",
                "story",
                "article",
                "blog",
                "sentence",
                "emoji",
            )
            if any(marker in normalized_payload for marker in writing_markers):
                return normalized_payload

        # Natural sentence variants from voice input.
        embedded_patterns = (
            r"\bi want you to write(?: this)? (?P<v>.+)$",
            r"\bi need you to write(?: this)? (?P<v>.+)$",
            r"\bcan you write(?: this)? (?P<v>.+)$",
            r"\bcould you write(?: this)? (?P<v>.+)$",
            r"\bplease write(?: this)? (?P<v>.+)$",
        )
        for pattern in embedded_patterns:
            match = re.search(pattern, text)
            if not match:
                continue
            payload = (match.group("v") or "").strip(" ,.")
            if payload:
                return payload
        return None

    @staticmethod
    def _is_volume_up(text: str) -> bool:
        if text in {"volume up", "sound up"}:
            return True
        if "volume" not in text and "sound" not in text:
            return False
        return any(
            phrase in text
            for phrase in ("increase", "raise", "up", "higher", "louder")
        )

    @staticmethod
    def _is_volume_down(text: str) -> bool:
        if text in {"volume down", "sound down"}:
            return True
        if "volume" not in text and "sound" not in text:
            return False
        return any(
            phrase in text
            for phrase in ("decrease", "lower", "down", "quieter", "softer")
        )

    @staticmethod
    def _extract_volume_set(text: str) -> int | None:
        patterns = (
            r"(?:set|make|turn)\s+(?:the\s+)?(?:volume|sound)\s+(?:to\s+)?(\d{1,3})\s*(?:percent|%)?",
            r"(?:volume|sound)\s+(\d{1,3})\s*(?:percent|%)?",
        )
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                value = int(match.group(1))
                return max(0, min(100, value))
        return None

    @staticmethod
    def _is_volume_mute(text: str) -> bool:
        return text in {
            "mute",
            "mute volume",
            "mute sound",
            "turn off volume",
            "silence",
        }

    @staticmethod
    def _is_volume_unmute(text: str) -> bool:
        return text in {
            "unmute",
            "unmute volume",
            "unmute sound",
            "turn on volume",
            "restore sound",
        }

    @staticmethod
    def _extract_memory_save(text: str) -> str | None:
        prefixes = ("remember that ", "remember ")
        for prefix in prefixes:
            if text.startswith(prefix):
                payload = text[len(prefix) :].strip()
                return payload or None
        return None

    @staticmethod
    def _extract_memory_forget(text: str) -> str | None:
        if text in {"forget everything", "clear memory", "forget all memory"}:
            return "everything"
        prefixes = ("forget my ", "forget ", "delete my ", "delete ")
        for prefix in prefixes:
            if text.startswith(prefix):
                payload = text[len(prefix) :].strip()
                return payload or ""
        return None

    @staticmethod
    def _extract_memory_recall(text: str) -> str | None:
        exact = {
            "what do you remember",
            "what do you remember about me",
            "tell me what you remember",
            "who am i",
            "do you know my name",
            "do you know who i am",
            "where is my name",
            "where's my name",
            "what are my details",
            "what apps do i use",
            "what app do i use",
            "what are my favorite songs",
        }
        if text in exact:
            return text
        if re.search(r"\bwhere do i (live|stay)\b", text):
            return "location"
        if re.search(r"\bwhere i live\b", text):
            return "location"
        prefixes = ("what is my ", "what's my ", "tell me my ", "what are my ")
        for prefix in prefixes:
            if text.startswith(prefix):
                payload = text[len(prefix) :].strip()
                return payload or ""
        return None

    @staticmethod
    def _is_sleep(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {
            "sleep",
            "sleep now",
            "go sleep",
            "go to sleep",
            "assistant sleep",
            "danny sleep",
            "danny sleep now",
            "then sleep",
            "please sleep",
        }:
            return True
        return bool(
            re.match(
                r"^(?:then|please|ok|okay|hey|danny)?\s*(?:go\s+to\s+|go\s+)?sleep(?:\s+now)?$",
                compact,
            )
        )

    @staticmethod
    def _is_wake(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return compact in {"wake up", "wake", "start listening"}

    @staticmethod
    def _is_time_query(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        phrases = {
            "what is the time",
            "what s the time",
            "what time is it",
            "tell me the time",
            "tell me time",
            "time now",
            "current time",
            "what is time now",
        }
        if compact in phrases:
            return True
        return bool(
            re.search(
                r"\b(?:what|tell)\b.*\btime\b",
                compact,
            )
        )

    @staticmethod
    def _is_emotion_check(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        phrases = {
            "what is my mood",
            "what s my mood",
            "what is my emotion",
            "what s my emotion",
            "check my emotion",
            "check my mood",
            "analyze my mood",
            "analyse my mood",
            "am i sad",
            "am i happy",
            "am i angry",
            "am i neutral",
            "am i scared",
            "am i fearful",
            "am i surprised",
            "am i disgusted",
        }
        if compact in phrases:
            return True
        return bool(
            re.search(r"\b(mood|emotion)\b", compact)
            and re.search(r"\b(check|analy[sz]e|what|am i)\b", compact)
        )

    @staticmethod
    def _extract_weather_query(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9\s']", " ", text.lower())
        compact = " ".join(compact.split())
        if not compact:
            return None
        trailing = r"(?:\s+(?:today|tonight|now|right now|outside|please))?"
        patterns = (
            rf"^(?:what(?:'s| is)|how(?:'s| is))\s+(?:the\s+)?weather(?:\s+like)?\s+(?:in|of|for|at)\s+.+{trailing}$",
            rf"^weather\s+(?:in|of|for|at)\s+.+{trailing}$",
            rf"^temperature\s+(?:in|of|for|at)\s+.+{trailing}$",
            rf"^(?:do i need to wear|should i wear)\s+.+\s+(?:in|of|for|at)\s+.+{trailing}$",
            rf"^do i need\s+(?:to wear\s+)?(?:a|an)?\s*.+\s+(?:in|of|for|at)\s+.+{trailing}$",
        )
        if any(re.match(pattern, compact) for pattern in patterns):
            return compact
        return None

    @staticmethod
    def _is_screen_help(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        phrases = {
            "screen help",
            "help with this screen",
            "what is on my screen",
            "what s on my screen",
            "analyze my screen",
            "check my screen",
            "read my screen",
            "understand this screen",
        }
        if compact in phrases:
            return True
        return bool(
            re.search(
                r"\b(screen|window)\b.*\b(help|analyze|read|explain)\b",
                compact,
            )
        )

    @staticmethod
    def _extract_reply_style(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {
            "reply short",
            "short replies",
            "use short replies",
            "be brief",
            "keep it brief",
            "concise replies",
            "set reply style short",
            "set reply style to short",
        }:
            return "short"
        if compact in {
            "reply detailed",
            "detailed replies",
            "long replies",
            "use detailed replies",
            "explain in detail",
            "set reply style detailed",
            "set reply style to detailed",
            "set reply style long",
            "set reply style to long",
        }:
            return "detailed"
        if compact in {
            "reply balanced",
            "balanced replies",
            "normal replies",
            "set reply style balanced",
            "set reply style to balanced",
            "set reply style normal",
            "set reply style to normal",
        }:
            return "balanced"
        if compact in {
            "reply auto",
            "adaptive replies",
            "set reply style auto",
            "set reply style to auto",
            "use adaptive replies",
        }:
            return "auto"
        return None

    @staticmethod
    def _extract_correction_add(text: str) -> str | None:
        patterns = (
            r"^correct\s+(.+?)\s+to\s+(.+)$",
            r"^replace\s+(.+?)\s+with\s+(.+)$",
            r"^when i say\s+(.+?)\s+i mean\s+(.+)$",
            r"^add correction\s+(.+?)\s+to\s+(.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            wrong = match.group(1).strip(" \"'.,")
            right = match.group(2).strip(" \"'.,")
            if wrong and right:
                return f"{wrong}|||{right}"
        return None

    @staticmethod
    def _extract_correction_remove(text: str) -> str | None:
        patterns = (
            r"^remove correction\s+(.+)$",
            r"^delete correction\s+(.+)$",
            r"^forget correction\s+(.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            value = match.group(1).strip(" \"'.,")
            if value:
                return value
        return None

    @staticmethod
    def _is_correction_list(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return compact in {
            "list corrections",
            "show corrections",
            "show my corrections",
            "what are my corrections",
        }

    @staticmethod
    def _extract_todo_add(text: str) -> str | None:
        patterns = (
            r"^(?:add|create|new)\s+(?:a\s+)?(?:todo|to do|task)\s+(.+)$",
            r"^(?:remember|note)\s+(?:this\s+)?task\s+(.+)$",
            r"^add to(?: my)? (?:todo|to do|task) list\s+(.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            payload = match.group(1).strip(" ,.")
            if payload:
                return payload
        return None

    @staticmethod
    def _is_todo_list(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return compact in {
            "todo list",
            "to do list",
            "list todos",
            "list tasks",
            "show todos",
            "show my tasks",
            "what are my tasks",
            "what is on my todo list",
        }

    @staticmethod
    def _extract_todo_done(text: str) -> str | None:
        patterns = (
            r"^(?:mark|set|complete|finish|done)\s+(?:task|todo)\s+(.+?)(?:\s+as\s+done|\s+done)?$",
            r"^(?:mark\s+)?(?:task|todo)\s+(.+)\s+done$",
            r"^complete\s+(.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            payload = match.group(1).strip(" ,.")
            if payload:
                return payload
        return None

    @staticmethod
    def _extract_todo_remove(text: str) -> str | None:
        patterns = (
            r"^(?:remove|delete)\s+(?:task|todo)\s+(.+)$",
            r"^drop\s+task\s+(.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            payload = match.group(1).strip(" ,.")
            if payload:
                return payload
        return None

    @staticmethod
    def _extract_todo_clear(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {
            "clear completed tasks",
            "clear completed todos",
            "clear done tasks",
            "clear done todos",
        }:
            return "completed"
        if compact in {
            "clear todo list",
            "clear to do list",
            "clear all tasks",
            "delete all tasks",
            "remove all tasks",
        }:
            return "all"
        return None

    @staticmethod
    def _extract_skill_generate(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9\s_-]", " ", (text or "").lower())
        compact = " ".join(compact.split())
        patterns = (
            r"^(?:create|build|generate)\s+(?:a\s+|an\s+)?(?:new\s+)?skill\s+(?P<name>[a-z0-9 _-]{2,60})\s+(?:that\s+|to\s+|so\s+that\s+)?(?P<desc>.+)$",
            r"^(?:create|build|generate)\s+(?:a\s+|an\s+)?(?:new\s+)?skill\s+called\s+(?P<name>[a-z0-9 _-]{2,60})\s+(?:that\s+|to\s+|so\s+that\s+)?(?P<desc>.+)$",
            r"^make\s+(?:a\s+|an\s+)?(?:new\s+)?skill\s+(?P<name>[a-z0-9 _-]{2,60})\s+(?:that\s+|to\s+|so\s+that\s+)?(?P<desc>.+)$",
            r"^make\s+(?:a\s+|an\s+)?(?:new\s+)?skill\s+called\s+(?P<name>[a-z0-9 _-]{2,60})\s+(?:that\s+|to\s+|so\s+that\s+)?(?P<desc>.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, compact, flags=re.IGNORECASE)
            if not match:
                continue
            name = (match.group("name") or "").strip(" ,.")
            desc = (match.group("desc") or "").strip(" ,.")
            if name and desc:
                return f"{name}|||{desc}"
        return None

    @staticmethod
    def _extract_skill_install(text: str) -> str | None:
        match = re.match(
            r"^(?:install|enable)\s+skill\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        value = (match.group(1) or "").strip(" ,.")
        return value or None

    @staticmethod
    def _is_skill_list(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return compact in {
            "list skills",
            "show skills",
            "show installed skills",
            "what skills do i have",
            "what skills are installed",
        }

    @staticmethod
    def _extract_skill_remove(text: str) -> str | None:
        match = re.match(
            r"^(?:remove|delete|uninstall)\s+skill\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        value = (match.group(1) or "").strip(" ,.")
        return value or None

    @staticmethod
    def _is_skill_reload(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return compact in {
            "reload skills",
            "refresh skills",
            "reload skill registry",
            "refresh skill registry",
        }

    @staticmethod
    def _extract_email_send(text: str) -> str | None:
        patterns = (
            r"^send email to\s+\S+@\S+\s+subject\s+.+\s+(?:body|message|content)\s+.+$",
            r"^email\s+\S+@\S+\s+subject\s+.+\s+(?:body|message|content)\s+.+$",
            r"^send mail to\s+\S+@\S+\s+subject\s+.+\s+(?:body|message|content)\s+.+$",
            r"^(?:send\s+)?(?:an?\s+)?(?:email|mail)\s+to\s+.+$",
            r"^send\s+(?:an?\s+)?(?:email|mail)\s+.+$",
            r"^(?:email|mail)\s+.+$",
            r"^send\s+email\s+.+$",
            r"^send\s+mail\s+.+$",
        )
        for pattern in patterns:
            if re.match(pattern, text, flags=re.IGNORECASE):
                return text
        return None

    @staticmethod
    def _extract_reminder_set(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9:\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if "alarm" in compact:
            return None
        patterns = (
            r"^remind me to .+\s+(?:in|after|at)\s+.+$",
            r"^set reminder to .+\s+(?:in|after|at)\s+.+$",
            r"^set reminder (?:in|after|at)\s+.+\s+to\s+.+$",
            r"^reminder (?:in|after|at)\s+.+\s+to\s+.+$",
        )
        for pattern in patterns:
            if re.match(pattern, compact, flags=re.IGNORECASE):
                return compact
        return None

    @staticmethod
    def _is_reminder_list(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return compact in {
            "list reminders",
            "show reminders",
            "what reminders do i have",
            "my reminders",
            "upcoming reminders",
        }

    @staticmethod
    def _extract_reminder_cancel(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {"cancel next reminder", "remove next reminder", "delete next reminder"}:
            return "next"
        match = re.match(
            r"^(?:cancel|remove|delete)\s+reminder\s+(.+)$",
            compact,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        payload = (match.group(1) or "").strip(" ,.")
        return payload or "next"

    @staticmethod
    def _extract_window_manage(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        patterns = (
            r"\bminimize\b.*\b(window|app)\b",
            r"\bmaximize\b.*\b(window|app)\b",
            r"\brestore\b.*\b(window|app)\b",
            r"\bclose\b.*\b(window|app|tab)\b",
            r"\bsnap\b.*\b(window|app)\b.*\b(left|right)\b",
            r"\bmove\b.*\bwindow\b.*\b(left|right)\b",
            r"\bwindow\b.*\b(left|right)\b.*\b(side|sided)?\b",
            r"\b(left|right)\b.*\bside\b.*\bwindow\b",
            r"\b(next|previous|switch)\b.*\bwindow\b",
            r"\balt tab\b",
        )
        if any(re.search(pattern, compact) for pattern in patterns):
            return compact
        if compact in {
            "minimize window",
            "maximize window",
            "restore window",
            "close window",
            "switch window",
            "next window",
            "previous window",
            "snap window left",
            "snap window right",
        }:
            return compact
        return None

    @staticmethod
    def _is_alarm_stop(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if "alarm" not in compact:
            return False
        phrases = {
            "stop alarm",
            "stop the alarm",
            "danny stop alarm",
            "danny stop the alarm",
            "alarm stop",
            "dismiss alarm",
            "silence alarm",
            "turn off alarm",
            "alarm off",
            "danny alarm off",
            "stop the alaram",
            "turn alarm off",
            "shut off alarm",
        }
        if compact in phrases:
            return True
        return bool(
            re.search(
                r"\b(stop|dismiss|silence|turn off)\b.*\balarm\b",
                compact,
            )
            or re.search(
                r"\balarm\b.*\b(off|stop)\b",
                compact,
            )
        )

    @staticmethod
    def _is_alarm_cancel(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if "alarm" not in compact:
            return False
        phrases = {
            "cancel alarm",
            "cancel the alarm",
            "cancel upcoming alarm",
            "cancel the upcoming alarm",
            "delete alarm",
            "remove alarm",
            "clear alarm",
            "clear upcoming alarm",
            "cancel upcomming alarm",
            "cancel next alarm",
            "remove upcoming alarm",
        }
        if compact in phrases:
            return True
        return bool(
            re.search(
                r"\b(cancel|delete|remove|clear)\b.*\balarm\b",
                compact,
            )
        )

    @staticmethod
    def _extract_alarm_set(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9:\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if "alarm" not in compact:
            return None
        if re.search(r"\b(stop|cancel|delete|remove|clear|dismiss|silence)\b", compact):
            return None
        compact = re.sub(r"^(?:danny\s+)?sit\s+in\s+the\s+alarm\b", "set alarm", compact)
        compact = re.sub(r"^(?:danny\s+)?sit\s+an?\s+alarm\b", "set alarm", compact)
        compact = re.sub(r"\balaram\b", "alarm", compact)
        patterns = (
            r"^(?:set\s+)?(?:an?\s+)?alarm\s+(?:for|after|in|at)\s+.+$",
            r"^alarm\s+(?:for|after|in|at)\s+.+$",
            r"^set\s+alarm\s+.+$",
        )
        if any(re.match(pattern, compact) for pattern in patterns):
            return compact
        return None

    @staticmethod
    def _is_stop_writing(text: str) -> bool:
        normalized = " ".join(text.lower().split())
        if not normalized:
            return False
        if normalized in {
            "stop",
            "stop now",
            "stop it",
            "cancel",
            "cancel it",
            "cancel writing",
            "stop talking",
        }:
            return True
        compact = re.sub(r"[^a-z0-9\s']", " ", normalized)
        compact = " ".join(compact.split())
        tokens = compact.split()
        if not tokens:
            return False
        has_stop = any(
            token in {"stop", "cancel", "abort"}
            for token in tokens
        )
        has_write = any(
            token in {
                "write",
                "writing",
                "writting",
                "wrrtting",
                "typing",
                "type",
                "generate",
                "generating",
                "generation",
            }
            or token.startswith("writ")
            for token in tokens
        )
        if has_stop and has_write:
            return True
        patterns = (
            r"\bstop\s+(?:the\s+)?(?:writing|writting|wrrtting|typing|generating)\b",
            r"\b(?:danny\s+)?stop\s+(?:writing|typing|generating)\b",
            r"\bstop\s+(?:writing|typing|generating)\s+(?:danny|now)\b",
            r"\bhe\s+stop\s+writing\b",
            r"\bstop\s+write\b",
        )
        return any(re.search(pattern, compact) for pattern in patterns)

    @staticmethod
    def _is_continue(text: str) -> bool:
        return text in {
            "continue",
            "continue talking",
            "continue speaking",
            "resume",
            "resume talking",
            "resume speaking",
            "keep going",
            "go on",
        }

    @staticmethod
    def _is_pause_media(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {
            "pause",
            "pause it",
            "pause video",
            "pause the video",
            "pause media",
            "pause song",
            "pause music",
            "play pause",
            "toggle pause",
            "toggle play pause",
        }:
            return True
        return bool(
            re.match(
                r"^(?:please\s+)?pause(?:\s+(?:it|this|video|the video|media|music|song))?$",
                compact,
            )
        )

    @staticmethod
    def _is_send(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {
            "send",
            "send it",
            "send this",
            "send now",
            "send message",
            "hit enter",
            "press enter",
            "press the enter key",
            "hit the enter key",
            "click send",
            "click send message",
            "click on send",
            "click on send message",
            "tap send",
            "tap send message",
            "press send",
            "press send button",
            "hit send",
            "hit send button",
        }:
            return True
        if re.match(
            r"^(?:please\s+)?(?:send|submit)(?:\s+(?:it|this|now|message))?$",
            compact,
        ):
            return True
        if re.match(
            r"^(?:please\s+)?(?:click|tap|press|hit)(?:\s+on)?\s+send(?:\s+(?:button|message))?$",
            compact,
        ):
            return True
        return False

    @staticmethod
    def _is_clear_everything(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {
            "clear everything",
            "clear all",
            "clear this",
            "clear screen",
            "clear the screen",
            "clear terminal",
            "clear command line",
        }:
            return True
        return bool(
            re.match(
                r"^(?:please\s+)?clear\s+(?:everything|all|this|screen|the screen|terminal|command line)$",
                compact,
            )
        )

    @staticmethod
    def _extract_delete_sentence(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        patterns = (
            r"\b(?:delete|remove)\s+(?:the\s+)?last\s+sentence\b",
            r"\b(?:delete|remove)\s+(?:the\s+)?sentence\b",
            r"\b(?:delete|remove)\s+(?:the\s+)?last\s+paragraph\b",
            r"\b(?:delete|remove)\s+(?:the\s+)?last\s+line\b",
        )
        if any(re.search(pattern, compact) for pattern in patterns):
            return "__last_sentence__"
        return None

    @staticmethod
    def _extract_backspace_count(text: str) -> int | None:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if not compact:
            return None
        if compact.startswith(("delete ", "remove ")):
            return None
        if compact == "backspace":
            return 1
        if compact.startswith("backspace "):
            parts = compact.split()
            number_words = {
                "one": 1,
                "two": 2,
                "three": 3,
                "four": 4,
                "five": 5,
                "six": 6,
                "seven": 7,
                "eight": 8,
                "nine": 9,
                "ten": 10,
            }
            for token in parts[1:]:
                if token.isdigit():
                    value = int(token)
                    return max(1, min(200, value))
                if token in number_words:
                    return number_words[token]
            if "word" in compact:
                return 5
            return 1
        if re.search(r"\bbackspace\b", compact):
            parts = compact.split()
            number_words = {
                "one": 1,
                "two": 2,
                "three": 3,
                "four": 4,
                "five": 5,
                "six": 6,
                "seven": 7,
                "eight": 8,
                "nine": 9,
                "ten": 10,
            }
            for token in parts:
                if token.isdigit():
                    return max(1, min(200, int(token)))
                if token in number_words:
                    return number_words[token]
            return 1
        return None

    @staticmethod
    def _is_undo(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return compact in {
            "undo",
            "undo last word",
            "undo last sentence",
            "undo last line",
            "undo that",
            "undo last",
        }

    @staticmethod
    def _extract_delete_word(text: str) -> str | None:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if compact in {
            "delete last word",
            "delete the last word",
            "remove last word",
            "remove the last word",
        }:
            return ""
        for prefix in (
            "delete the word ",
            "remove the word ",
            "delete word ",
            "remove word ",
            "delete ",
            "remove ",
        ):
            if compact.startswith(prefix):
                payload = compact[len(prefix) :].strip()
                if not payload:
                    return ""
                if "last word" in payload:
                    return ""
                if "backspace" in payload:
                    return ""
                return payload
        return None
