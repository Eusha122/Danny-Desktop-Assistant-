from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
from threading import Lock, Thread
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi import HTTPException

from .config import load_app_config, load_config_payload, save_config_payload
from .models import (
    ActionModeRequest,
    ActionModeResponse,
    AppShortcutDeleteResponse,
    AppShortcutItem,
    AppShortcutListResponse,
    AppShortcutUpsertRequest,
    AlarmActionResponse,
    AlarmItem,
    AlarmListResponse,
    AssistantStatus,
    CommandRequest,
    CommandResponse,
    CorrectionRequest,
    CorrectionRemoveRequest,
    ConfigResponse,
    EmotionCheckResponse,
    EmailContactDeleteResponse,
    EmailContactItem,
    EmailContactListResponse,
    EmailContactUpsertRequest,
    EmailSendRequest,
    EmailSendResponse,
    EmailSettingsRequest,
    EmailSettingsResponse,
    GestureProcessRequest,
    GestureProcessResponse,
    HealthResponse,
    IntentType,
    MemoryFactValues,
    MemoryImportRequest,
    MemoryImportResponse,
    MemorySnapshotResponse,
    PathStatus,
    PreferencesResponse,
    ReminderActionResponse,
    ReminderCreateRequest,
    ReminderItemModel,
    ReminderListResponse,
    ReplyStyleRequest,
    SkillGenerateRequest,
    SkillGenerateResponse,
    SkillInstallRequest,
    SkillInstallResponse,
    SkillItemModel,
    SkillListResponse,
    SkillPendingDetailResponse,
    SkillReloadResponse,
    SkillRemoveResponse,
    TTSStopResponse,
    TTSSpeakRequest,
    TTSSpeakResponse,
    TodoActionRequest,
    TodoActionResponse,
    TodoCreateRequest,
    TodoItemModel,
    TodoListResponse,
    VoiceProcessRequest,
    VoiceProcessResponse,
)
from .services.actions import ActionExecutor
from .services.alarm import AlarmService
from .services.brain import LLMAdapter
from .services.email import EmailService
from .services.emotion import EmotionResult, EmotionService
from .services.gesture import GestureService
from .services.intent import IntentRouter, ParsedIntent
from .services.memory import MemoryService
from .services.preferences import PreferencesService
from .services.reminder import ReminderService
from .services.skills import (
    SkillGeneratorService,
    SkillRegistryService,
    SkillStore,
    SkillStoredItem,
    SkillVerifierService,
)
from .services.speech import SpeechToTextService
from .services.todo import TodoService
from .services.tts import TTSService
from .services.wake import WakeWordService
from .services.weather import WeatherService
from .state import (
    PendingConfirmation,
    PendingEmailDraft,
    PendingSkillInstall,
    RuntimeState,
)


def create_app() -> FastAPI:
    config = load_app_config()
    state = RuntimeState()
    intent_router = IntentRouter(wake_word=config.wake_word)
    action_executor = ActionExecutor(
        app_aliases=config.app_aliases,
        site_aliases=config.site_aliases,
        dry_run=config.actions_dry_run,
    )
    llm_adapter = LLMAdapter(
        runtime=config.llm_runtime,
        model=config.llm_runtime_model,
        api_base=config.llm_api_base,
        timeout_seconds=config.llm_timeout_seconds,
        options={
            "num_ctx": config.llm_num_ctx,
            "num_predict": config.llm_num_predict,
            "temperature": config.llm_temperature,
        },
        enabled=config.llm_enabled,
    )
    llm_lock = Lock()
    write_lock = Lock()
    wake_service = WakeWordService(
        wake_word=config.wake_word,
        model_path=config.wake_model_path,
    )
    stt_service = SpeechToTextService(model_dir=config.stt_model_dir)
    memory_service = MemoryService(
        db_path=config.memory_db_path,
        enabled=config.memory_enabled,
        auto_capture=config.memory_auto_capture,
    )
    todo_service = TodoService(file_path=Path.cwd() / "config" / "todo.json")
    preferences_service = PreferencesService(
        file_path=Path.cwd() / "config" / "preferences.json"
    )
    email_service = EmailService(file_path=Path.cwd() / "config" / "email_settings.json")

    gesture_service = GestureService(model_path=config.gesture_model_path)
    tts_service = TTSService(
        backend=config.tts_backend,
        piper_exe_path=config.piper_exe_path,
        voice_model_path=config.tts_voice_model_path,
        voice_config_path=config.tts_voice_config_path,
        edge_tts_voice=config.edge_tts_voice,
    )
    alarm_audio_file = Path.cwd() / "jeremayjimenez-thailand-eas-alarm-2006-266492.mp3"

    def _speak_alarm_reminder(text: str) -> None:
        result = tts_service.speak(text)
        if result.started:
            state.last_tts_text = text
            state.last_tts_started_at = datetime.now(timezone.utc)
            state.last_tts_speech_id = result.speech_id

    def _speak_general_reminder(text: str) -> None:
        result = tts_service.speak(text)
        if result.started:
            state.last_tts_text = text
            state.last_tts_started_at = datetime.now(timezone.utc)
            state.last_tts_speech_id = result.speech_id

    def _set_alarm_volume(percent: int) -> None:
        action_executor.set_system_volume_percent(percent=percent, force=True)

    alarm_service = AlarmService(
        audio_file=alarm_audio_file,
        on_reminder=_speak_alarm_reminder,
        on_set_volume_percent=_set_alarm_volume,
    )
    reminder_service = ReminderService(
        file_path=Path.cwd() / "config" / "reminders.json",
        on_due=_speak_general_reminder,
    )
    skill_store = SkillStore(skills_root=Path.cwd() / "backend" / "app" / "skills")
    skill_verifier = SkillVerifierService()
    skill_generator = SkillGeneratorService(
        llm_adapter=llm_adapter,
        store=skill_store,
        verifier=skill_verifier,
    )
    skill_registry = SkillRegistryService(
        store=skill_store,
        registry_path=Path.cwd() / "config" / "skills_registry.json",
    )
    weather_service = WeatherService(
        timeout_seconds=config.weather_timeout_seconds,
        cache_ttl_seconds=config.weather_cache_ttl_seconds,
        cache_file=Path.cwd() / "config" / "weather_cache.json",
    )
    emotion_service = EmotionService(
        model_json_path=config.emotion_model_json_path,
        model_weights_path=config.emotion_model_weights_path,
        camera_index=config.emotion_camera_index,
        sample_seconds=config.emotion_sample_seconds,
    )
    app = FastAPI(title=config.app_name, version=config.version)
    app.add_middleware(
        CORSMiddleware,
        # Desktop webview and local dev can use different local origins/ports.
        # Keep this permissive for local assistant runtime.
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    action_confirmation_enabled = (
        os.getenv("DANNY_ACTION_CONFIRM", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )

    @app.on_event("startup")
    def startup() -> None:
        wake_service.start()
        stt_service.start()
        gesture_service.start()
        tts_service.start()
        alarm_service.start()
        reminder_service.start()
        loaded, errors = skill_registry.reload()
        if errors:
            state.last_skill_verifier_status = "; ".join(errors[:2])
        else:
            state.last_skill_verifier_status = f"Loaded {loaded} skill(s)."
        state.llm_loaded = llm_adapter.healthcheck()

    @app.on_event("shutdown")
    def shutdown() -> None:
        alarm_service.stop()
        reminder_service.stop()
        wake_service.stop()
        stt_service.stop()
        gesture_service.stop()
        tts_service.stop()
        action_executor.close()

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=config.app_name,
            timestamp_utc=datetime.now(timezone.utc),
        )

    @app.get("/status", response_model=AssistantStatus)
    def status() -> AssistantStatus:
        remaining = _conversation_seconds_remaining()
        gesture_status = gesture_service.status()
        emotion_status = emotion_service.status()
        alarms, active_alarm_id = alarm_service.list_alarms()
        state.emotion_runtime_ready = emotion_status.runtime_ready
        state.emotion_last_label = emotion_status.last_label
        state.emotion_last_confidence = emotion_status.last_confidence
        state.emotion_last_error = emotion_status.last_error
        state.emotion_checked_at_utc = emotion_status.checked_at_utc
        return AssistantStatus(
            app_name=config.app_name,
            version=config.version,
            wake_word=config.wake_word,
            gesture_enabled=state.gesture_enabled,
            speech_enabled=state.speech_enabled,
            llm_loaded=state.llm_loaded,
            memory_enabled=memory_service.enabled,
            memory_fact_count=memory_service.fact_count(),
            conversation_active=remaining > 0,
            conversation_seconds_remaining=remaining,
            pending_write=state.pending_write_request is not None,
            pending_media=bool(state.pending_media_options),
            sleeping=state.sleeping,
            writing_in_progress=state.writing_in_progress,
            writing_generation_in_progress=state.writing_generation_in_progress,
            wake_service_running=wake_service.running,
            stt_service_running=stt_service.running,
            gesture_service_running=gesture_service.running,
            gesture_runtime_ready=gesture_status.runtime_ready,
            gesture_last_action=gesture_status.last_action,
            gesture_last_error=gesture_status.last_error,
            tts_service_running=tts_service.running,
            tts_playing=tts_service.playing,
            tts_speech_id=tts_service.speech_id,
            tts_backend_active=tts_service.backend_active,
            tts_last_error=tts_service.last_error,
            tts_resume_available=tts_service.resume_available,
            actions_dry_run=action_executor.dry_run,
            pending_confirmation=state.pending_confirmation is not None,
            pending_email=state.pending_email_draft is not None,
            pending_skill_generation=state.pending_skill_generation,
            pending_skill_install=state.pending_skill_install is not None,
            installed_skill_count=len(skill_registry.list_installed()),
            last_skill_verifier_status=state.last_skill_verifier_status,
            alarms_count=len(alarms),
            alarm_active=active_alarm_id is not None,
            active_alarm_id=active_alarm_id,
            emotion_runtime_ready=state.emotion_runtime_ready,
            emotion_last_label=state.emotion_last_label,
            emotion_last_confidence=state.emotion_last_confidence,
            emotion_last_error=state.emotion_last_error,
            emotion_checked_at_utc=state.emotion_checked_at_utc,
        )

    @app.get("/config", response_model=ConfigResponse)
    def current_config() -> ConfigResponse:
        return ConfigResponse(
            config_file=str(config.config_file),
            wake_word=config.wake_word,
            actions_dry_run=action_executor.dry_run,
            llm_enabled=config.llm_enabled,
            llm_runtime=config.llm_runtime,
            llm_runtime_model=config.llm_runtime_model,
            llm_api_base=config.llm_api_base,
            llm_timeout_seconds=config.llm_timeout_seconds,
            llm_num_ctx=config.llm_num_ctx,
            llm_num_predict=config.llm_num_predict,
            llm_temperature=config.llm_temperature,
            conversation_session_seconds=config.conversation_session_seconds,
            memory_enabled=config.memory_enabled,
            memory_auto_capture=config.memory_auto_capture,
            barge_in_enabled=config.barge_in_enabled,
            memory_db_path=PathStatus(
                path=str(config.memory_db_path),
                exists=config.memory_db_path.exists(),
            ),
            llm_model_dir=PathStatus(
                path=str(config.llm_model_dir),
                exists=config.llm_model_dir.exists(),
            ),
            stt_model_dir=PathStatus(
                path=str(config.stt_model_dir),
                exists=config.stt_model_dir.exists(),
            ),
            tts_voice_model_path=PathStatus(
                path=str(config.tts_voice_model_path),
                exists=config.tts_voice_model_path.exists(),
            ),
            tts_voice_config_path=PathStatus(
                path=str(config.tts_voice_config_path),
                exists=config.tts_voice_config_path.exists(),
            ),
            tts_backend=config.tts_backend,
            piper_exe_path=PathStatus(
                path=str(config.piper_exe_path),
                exists=config.piper_exe_path.exists(),
            ),
            edge_tts_voice=config.edge_tts_voice,
            wake_model_path=PathStatus(
                path=str(config.wake_model_path),
                exists=config.wake_model_path.exists(),
            ),
            gesture_model_path=PathStatus(
                path=str(config.gesture_model_path),
                exists=config.gesture_model_path.exists(),
            ),
            weather_cache_ttl_seconds=config.weather_cache_ttl_seconds,
            weather_timeout_seconds=config.weather_timeout_seconds,
            emotion_model_json_path=PathStatus(
                path=str(config.emotion_model_json_path),
                exists=config.emotion_model_json_path.exists(),
            ),
            emotion_model_weights_path=PathStatus(
                path=str(config.emotion_model_weights_path),
                exists=config.emotion_model_weights_path.exists(),
            ),
            emotion_camera_index=config.emotion_camera_index,
            emotion_sample_seconds=config.emotion_sample_seconds,
        )

    @app.post("/emotion/check", response_model=EmotionCheckResponse)
    def emotion_check() -> EmotionCheckResponse:
        emotion_result, gesture_paused = _run_emotion_check()
        message = _format_emotion_reply("what is my mood", emotion_result)
        return EmotionCheckResponse(
            ok=emotion_result.ok,
            label=emotion_result.label,
            confidence=emotion_result.confidence,
            message=message,
            error_code=emotion_result.error_code,
            gesture_temporarily_paused=gesture_paused,
        )

    def _is_yes(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if not compact:
            return False
        yes_terms = {
            "yes",
            "yeah",
            "yep",
            "ok",
            "okay",
            "sure",
            "confirm",
            "do it",
            "go ahead",
        }
        if compact in yes_terms:
            return True
        return compact.startswith(
            ("yes ", "yeah ", "yep ", "ok ", "okay ", "sure ", "confirm ", "go ahead ")
        )

    def _is_no(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if not compact:
            return False
        no_terms = {
            "no",
            "nope",
            "cancel",
            "stop",
            "dont",
            "don't",
            "do not",
        }
        if compact in no_terms:
            return True
        return compact.startswith(("no ", "nope ", "cancel ", "stop ", "do not "))

    def _is_creator_question(text: str) -> bool:
        lowered = " ".join((text or "").lower().split())
        patterns = (
            r"\bwho is your developer\b",
            r"\bdeveloper of danny\b",
            r"\bwho is the developer\b",
            r"\bwho made you\b",
            r"\bwho made u\b",
            r"\bwho created you\b",
            r"\bwho developed you\b",
            r"\bhow were you developed\b",
            r"\bwho built you\b",
            r"\bwho is your creator\b",
            r"\bname of your creator\b",
            r"\bwho trained you\b",
            r"\bcreator of danny\b",
        )
        return any(re.search(pattern, lowered) for pattern in patterns)

    def _is_eusha_profile_question(text: str) -> bool:
        lowered = " ".join((text or "").lower().split())
        patterns = (
            r"\bwho is eusha\b",
            r"\btell me about eusha\b",
            r"\bsomething about eusha\b",
            r"\btell me something about eusha\b",
            r"\babout eusha\b",
            r"\bwho is your developer\b",
            r"\bwho is the developer\b",
            r"\bdeveloper of danny\b",
            r"\bwho made danny\b",
        )
        return any(re.search(pattern, lowered) for pattern in patterns)

    def _creator_short_reply() -> str:
        facts = memory_service.get_all()
        preferred = (
            (facts.get("preferred_name", []) or [None])[0]
            or (facts.get("name", []) or [None])[0]
            or "Eusha"
        )
        clean = " ".join(str(preferred).split()).strip()
        if not clean:
            clean = "Eusha"
        return f"I was developed by {clean}."

    def _eusha_profile_reply() -> str:
        return memory_service.developer_summary()

    def _is_capability_question(text: str) -> bool:
        lowered = " ".join((text or "").lower().split())
        patterns = (
            r"\bwhat can you do\b",
            r"\bwhat can youtube\b",
            r"\bwhat can you doo\b",
            r"\bhow can you help\b",
            r"\bwhat are your features\b",
            r"\bwhat do you do\b",
            r"\bwhat can danny do\b",
            r"\bhow does danny work\b",
            r"\bwhat is your capability\b",
            r"\bwhat are your capabilities\b",
        )
        return any(re.search(pattern, lowered) for pattern in patterns)

    def _capability_reply() -> str:
        return (
            "I can open apps and websites, search Google or YouTube, play YouTube or Spotify, "
            "control volume, type or write at your cursor, remember personal details you share, "
            "and continue voice conversation with wake-word control."
        )

    def _is_black_hole_question(text: str) -> bool:
        lowered = " ".join((text or "").lower().split())
        return bool(re.search(r"\bblack\s*holes?\b", lowered))

    def _black_hole_reply() -> str:
        return (
            "A black hole is a region of space where gravity is so strong that even light cannot escape. "
            "Most form when very massive stars collapse after they run out of fuel. "
            "The boundary is called the event horizon, and beyond it, escape is impossible. "
            "Black holes can range from stellar-mass objects to supermassive ones at galaxy centers."
        )

    def _emotion_target_from_text(text: str) -> str | None:
        compact = " ".join((text or "").lower().split())
        mapping = {
            "sad": "sad",
            "happy": "happy",
            "angry": "angry",
            "mad": "angry",
            "neutral": "neutral",
            "normal": "neutral",
            "fear": "fear",
            "fearful": "fear",
            "scared": "fear",
            "surprised": "surprise",
            "surprise": "surprise",
            "disgusted": "disgust",
            "disgust": "disgust",
        }
        for key, label in mapping.items():
            if re.search(rf"\bam i {re.escape(key)}\b", compact):
                return label
        return None

    def _format_emotion_reply(question_text: str, result: EmotionResult) -> str:
        if not result.ok or not result.label:
            return result.message or "I could not check your mood right now."
        confidence = float(result.confidence or 0.0)
        target = _emotion_target_from_text(question_text)
        if target:
            if result.label == target:
                return (
                    f"You look mostly {result.label} right now "
                    f"({confidence:.0f}% confidence)."
                )
            return (
                f"You look mostly {result.label} right now, not {target} "
                f"({confidence:.0f}% confidence)."
            )
        return (
            f"Your mood looks mostly {result.label} "
            f"({confidence:.0f}% confidence)."
        )

    def _run_emotion_check() -> tuple[EmotionResult, bool]:
        restore_gesture = state.gesture_enabled and gesture_service.enabled
        if restore_gesture:
            gesture_service.disable()
        try:
            emotion_result = emotion_service.analyze()
        finally:
            if restore_gesture:
                gesture_service.enable()
        emotion_status = emotion_service.status()
        state.emotion_runtime_ready = emotion_status.runtime_ready
        state.emotion_last_label = emotion_status.last_label
        state.emotion_last_confidence = emotion_status.last_confidence
        state.emotion_last_error = emotion_status.last_error
        state.emotion_checked_at_utc = emotion_status.checked_at_utc
        return emotion_result, restore_gesture

    def _format_alarm_local(when_utc: datetime) -> str:
        local_when = when_utc.astimezone()
        now_local = datetime.now().astimezone()
        if local_when.date() == now_local.date():
            return local_when.strftime("%I:%M %p").lstrip("0")
        if local_when.date() == (now_local + timedelta(days=1)).date():
            return f"tomorrow at {local_when.strftime('%I:%M %p').lstrip('0')}"
        return local_when.strftime("%b %d at %I:%M %p").replace(" 0", " ")

    def _parse_alarm_request(text: str) -> tuple[datetime | None, str | None]:
        compact = re.sub(r"[^a-z0-9:\s]", " ", (text or "").lower())
        compact = " ".join(compact.split())
        if "alarm" not in compact:
            return None, "Tell me when to set the alarm."

        def parse_number_phrase(raw: str) -> int | None:
            value = " ".join((raw or "").lower().replace("-", " ").split())
            if not value:
                return None
            if value.isdigit():
                return int(value)
            units = {
                "zero": 0,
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
                "eleven": 11,
                "twelve": 12,
                "thirteen": 13,
                "fourteen": 14,
                "fifteen": 15,
                "sixteen": 16,
                "seventeen": 17,
                "eighteen": 18,
                "nineteen": 19,
            }
            tens = {
                "twenty": 20,
                "thirty": 30,
                "forty": 40,
                "fifty": 50,
                "sixty": 60,
                "seventy": 70,
                "eighty": 80,
                "ninety": 90,
            }
            tokens = value.split()
            if not tokens:
                return None
            total = 0
            current = 0
            for token in tokens:
                if token in units:
                    current += units[token]
                    continue
                if token in tens:
                    current += tens[token]
                    continue
                if token == "hundred":
                    current = max(1, current) * 100
                    continue
                if token == "thousand":
                    current = max(1, current) * 1000
                    total += current
                    current = 0
                    continue
                return None
            return total + current

        rel_match = re.search(
            r"\b(?:after|in|for)\s+([a-z0-9\-\s]{1,30}?)\s*(seconds?|second|minutes?|minute|hours?|hour)\b",
            compact,
        )
        if rel_match:
            value = parse_number_phrase(rel_match.group(1))
            unit = rel_match.group(2)
            if value is None:
                return None, "I could not understand the alarm duration."
            if value <= 0:
                return None, "Alarm time must be greater than zero."
            if value > 10080:
                return None, "That alarm is too far in the future."
            if unit.startswith("second"):
                delta = timedelta(seconds=value)
            elif unit.startswith("minute"):
                delta = timedelta(minutes=value)
            else:
                delta = timedelta(hours=value)
            return datetime.now(timezone.utc) + delta, None

        abs_match = re.search(
            r"\bat\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b",
            compact,
            flags=re.IGNORECASE,
        )
        if not abs_match:
            abs_match = re.search(
                r"\bat\s+(\d{1,2})\s+(\d{2})\s*(am|pm)\b",
                compact,
                flags=re.IGNORECASE,
            )
            if abs_match:
                hour = int(abs_match.group(1))
                minute = int(abs_match.group(2))
                ampm = (abs_match.group(3) or "").lower()
            else:
                return None, "Tell me a time like 'after 10 minutes' or 'at 6:30 pm'."
        else:
            hour = int(abs_match.group(1))
            minute = int(abs_match.group(2) or 0)
            ampm = (abs_match.group(3) or "").lower()

        if minute < 0 or minute > 59:
            return None, "Minute must be between 0 and 59."
        if ampm:
            if hour < 1 or hour > 12:
                return None, "Hour must be 1 to 12 for am/pm times."
            if ampm == "pm" and hour != 12:
                hour += 12
            if ampm == "am" and hour == 12:
                hour = 0
        else:
            if hour < 0 or hour > 23:
                return None, "Hour must be between 0 and 23."

        now_local = datetime.now().astimezone()
        candidate_local = now_local.replace(
            hour=hour,
            minute=minute,
            second=0,
            microsecond=0,
        )
        if candidate_local <= now_local + timedelta(seconds=2):
            candidate_local = candidate_local + timedelta(days=1)
        return candidate_local.astimezone(timezone.utc), None

    def _set_alarm_from_request(text: str) -> tuple[str, bool, str | None, str | None]:
        when_utc, error = _parse_alarm_request(text)
        if when_utc is None:
            return error or "Could not parse alarm time.", False, "alarm:invalid_time", None
        alarm = alarm_service.add_alarm(when_utc)
        friendly_time = _format_alarm_local(when_utc)
        reply = (
            f"Alarm set for {friendly_time}. "
            "I will remind you one minute before and ring for up to 10 minutes."
        )
        return reply, True, "alarm:set", alarm.alarm_id

    def _format_todo_list_reply() -> str:
        tasks = todo_service.list_tasks(include_done=False)
        if not tasks:
            return "Your to-do list is empty."
        lines = ["Here are your current tasks:"]
        for index, item in enumerate(tasks[:12], start=1):
            lines.append(f"{index}. {item.text}")
        if len(tasks) > 12:
            lines.append(f"And {len(tasks) - 12} more tasks.")
        return "\n".join(lines)

    def _skill_to_model(item: SkillStoredItem) -> SkillItemModel:
        return SkillItemModel(
            skill_id=item.skill_id,
            name=item.name,
            slug=item.slug,
            description=item.description,
            status=item.status,
            created_at_utc=item.created_at_utc,
            verified=item.verified,
            verifier_report=item.verifier_report,
            trigger_hints=item.trigger_hints,
            capabilities=item.capabilities,
        )

    def _format_skill_list_reply() -> str:
        pending = skill_registry.list_pending()
        installed = skill_registry.list_installed()
        if not pending and not installed:
            return "No skills yet."
        lines: list[str] = []
        if installed:
            lines.append("Installed skills:")
            for item in installed[:10]:
                lines.append(f"- {item.name} ({item.slug})")
        if pending:
            lines.append("Pending skills:")
            for item in pending[:10]:
                status = "verified" if item.verified else "not verified"
                lines.append(f"- {item.name} ({item.skill_id}) [{status}]")
        return "\n".join(lines)

    def _format_skill_output_reply(result: dict[str, object], skill_name: str) -> str:
        if not isinstance(result, dict):
            return f"{skill_name} executed."
        if "message" in result and isinstance(result.get("message"), str):
            return str(result["message"])
        location = result.get("location")
        temp_c = result.get("temp_c")
        condition = result.get("condition_summary")
        jacket = result.get("jacket_recommendation")
        reason = result.get("reason")
        # Natural fallback for weather-style skill output when no explicit message is set.
        if temp_c is not None and condition and jacket:
            location_label = str(location).strip() if location else "your location"
            jacket_norm = str(jacket).strip().lower()
            try:
                temp_value = float(temp_c)
            except (TypeError, ValueError):
                temp_value = None
            if temp_value is not None:
                if jacket_norm == "yes":
                    return (
                        f"In {location_label}, it's {temp_value:.1f}C with {condition}, "
                        "so yes, you should wear a jacket."
                    )
                if jacket_norm == "no":
                    return (
                        f"In {location_label}, it's {temp_value:.1f}C with {condition}, "
                        "so you likely don't need a jacket."
                    )
        if any(value is not None for value in (location, temp_c, condition, jacket, reason)):
            parts: list[str] = []
            if location:
                parts.append(f"Location: {location}.")
            if temp_c is not None:
                parts.append(f"Temperature: {temp_c}C.")
            if condition:
                parts.append(f"Condition: {condition}.")
            if jacket:
                if str(jacket).lower() == "yes":
                    parts.append("Jacket recommendation: yes.")
                elif str(jacket).lower() == "no":
                    parts.append("Jacket recommendation: no.")
                else:
                    parts.append(f"Jacket recommendation: {jacket}.")
            if reason:
                parts.append(f"Reason: {reason}")
            return " ".join(parts)
        return f"{skill_name} executed successfully."

    def _parse_skill_generate_payload(query: str) -> tuple[str | None, str | None]:
        payload = (query or "").strip()
        if not payload:
            return None, None
        if "|||" in payload:
            name, description = payload.split("|||", 1)
            clean_name = " ".join(name.split()).strip(" ,.")
            clean_description = " ".join(description.split()).strip(" ,.")
            return clean_name or None, clean_description or None
        return None, None

    def _parse_email_payload(text: str) -> tuple[str | None, str | None, str | None]:
        normalized = " ".join((text or "").split()).strip()
        patterns = (
            r"^(?:send\s+)?(?:email|mail)\s+to\s+(?P<to>\S+@\S+)\s+subject\s+(?P<subject>.+?)\s+(?:body|message|content)\s+(?P<body>.+)$",
            r"^(?:email)\s+(?P<to>\S+@\S+)\s+subject\s+(?P<subject>.+?)\s+(?:body|message|content)\s+(?P<body>.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, normalized, flags=re.IGNORECASE)
            if not match:
                continue
            to_email = (match.group("to") or "").strip(" ,.")
            subject = (match.group("subject") or "").strip(" ,.")
            body = (match.group("body") or "").strip()
            if to_email and subject and body:
                return to_email, subject, body
        return None, None, None

    def _extract_email_target(text: str) -> str | None:
        normalized = " ".join((text or "").split()).strip()
        patterns = (
            r"^(?:send\s+)?(?:an?\s+)?(?:email|mail)\s+to\s+(?P<target>.+)$",
            r"^(?:email|mail)\s+(?P<target>.+)$",
            r"^send\s+email\s+(?P<target>.+)$",
            r"^send\s+mail\s+(?P<target>.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, normalized, flags=re.IGNORECASE)
            if not match:
                continue
            target = (match.group("target") or "").strip(" ,.")
            if not target:
                continue
            # In case STT injects extra trailing helper text.
            target = re.split(
                r"\s+(?:subject|body|message|content)\s+",
                target,
                flags=re.IGNORECASE,
                maxsplit=1,
            )[0].strip(" ,.")
            if target:
                return target
        return None

    def _pending_email_summary(draft: PendingEmailDraft) -> str:
        to_label = draft.to_label or draft.to_email or "contact"
        if draft.to_email:
            return f"to {to_label} ({draft.to_email})"
        return f"to {to_label}"

    def _clean_email_field_text(text: str, field: str) -> str:
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            return ""
        if field == "subject":
            cleaned = re.sub(
                r"^\s*(?:the\s+)?subject(?:\s+is)?\s*[:\-]?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = re.sub(
                r"^\s*(?:for\s+subject|subject\s+for)\s*[:\-]?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
        else:
            cleaned = re.sub(
                r"^\s*(?:the\s+)?(?:email\s+)?(?:body|message|content)(?:\s+is)?\s*[:\-]?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
        return cleaned.strip()

    def _wants_ai_email_draft(text: str, field: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
        compact = " ".join(compact.split())
        if not compact:
            return False

        if compact in {
            "you write it",
            "write it",
            "you write",
            "write for me",
            "draft it",
            "compose it",
            "generate it",
            "you decide",
            "make one",
            "make one for me",
        }:
            return True

        verbs = r"(?:write|draft|compose|generate|make|create)"
        if field == "subject":
            return bool(
                re.search(rf"\b{verbs}\b.*\bsubject\b", compact)
                or re.search(rf"\bsubject\b.*\b{verbs}\b", compact)
            )
        return bool(
            re.search(rf"\b{verbs}\b.*\b(?:body|message|content|email)\b", compact)
            or re.search(r"\b(?:body|message|content)\b.*\b(?:write|draft|compose|generate|make|create)\b", compact)
            or re.search(r"\bwrite\b.*\b(?:about|regarding|for)\b", compact)
        )

    def _generate_email_field_with_llm(
        field: str,
        draft: PendingEmailDraft,
        user_instruction: str,
    ) -> tuple[str | None, str | None, str | None]:
        if not llm_adapter.enabled:
            return None, None, "LLM drafting is disabled. Please say the exact text."
        if not llm_lock.acquire(timeout=1.5):
            return None, None, "LLM is busy right now. Please try again in a moment."
        try:
            saved_facts = memory_service.prompt_context(max_items=24)
            recipient = draft.to_label or draft.to_email or "recipient"
            if draft.to_email:
                recipient = f"{recipient} ({draft.to_email})"
            question_default = (
                "What should the subject be about?"
                if field == "subject"
                else "What is the main purpose of this email body?"
            )
            prompt = (
                "You are drafting one field for an email.\n"
                "Return exactly one JSON object and nothing else.\n"
                "JSON schema:\n"
                "{\"status\":\"ok|need_info\",\"content\":\"string\",\"question\":\"string\"}\n"
                f"Field to draft: {field}\n"
                f"Recipient: {recipient}\n"
                f"Current subject: {draft.subject or '- none'}\n"
                "Rules:\n"
                "- Use plain text only.\n"
                "- If user gave enough details, set status='ok' and fill content.\n"
                "- If details are missing/ambiguous, set status='need_info' with one short question.\n"
                "- Use saved facts when relevant. Never invent private facts.\n"
                "- If field is subject: short and professional (max 12 words).\n"
                "- If field is body: professional email format with greeting, concise body, and sign-off.\n\n"
                f"Saved facts:\n{saved_facts or '- none'}\n\n"
                f"User instruction:\n{user_instruction}\n"
            )
            options = {
                "num_ctx": min(int(config.llm_num_ctx), 1024),
                "num_predict": 180 if field == "subject" else 720,
                "temperature": 0.2,
            }
            llm_result = llm_adapter.generate(prompt, options_override=options)
        finally:
            llm_lock.release()

        if not llm_result.success:
            return None, None, llm_result.text or "Could not draft right now."

        payload = _extract_json_object(llm_result.text)
        if payload is not None:
            status = str(payload.get("status", "")).strip().lower()
            if status == "need_info":
                question = " ".join(str(payload.get("question", "")).split()).strip()
                return None, (question or question_default), None
            drafted = _cleanup_generated_text(str(payload.get("content", "")).strip())
        else:
            drafted = _cleanup_generated_text(llm_result.text)

        drafted = drafted.strip()
        if field == "subject":
            drafted = re.sub(r"^subject\s*[:\-]\s*", "", drafted, flags=re.IGNORECASE)
            drafted = " ".join(drafted.splitlines()).strip()
            if len(drafted) > 160:
                drafted = drafted[:160].rstrip(" .,:;")
        else:
            drafted = drafted.strip()

        if not drafted:
            return None, question_default, None
        return drafted, None, None

    def _resolve_pending_email(parsed: ParsedIntent) -> CommandResponse | None:
        draft = state.pending_email_draft
        if draft is None:
            return None
        if parsed.intent == IntentType.EMAIL_SEND:
            # User started a fresh email command; reset draft and let normal routing handle it.
            state.pending_email_draft = None
            return None
        def _email_confirm_yes() -> bool:
            if _is_yes(parsed.normalized_text):
                return True
            if parsed.intent == IntentType.SEND:
                return True
            compact = re.sub(r"[^a-z0-9\s]", " ", (parsed.normalized_text or "").lower())
            compact = " ".join(compact.split())
            return compact in {
                "yes send",
                "yes send it",
                "okay send",
                "ok send",
                "go ahead send",
                "confirm send",
            }

        # Let non-email commands interrupt the email flow naturally.
        email_flow_intents = {
            IntentType.UNKNOWN,
            IntentType.EMAIL_SEND,
            IntentType.SEND,
            IntentType.WRITE_REQUEST,
            IntentType.TYPE_TEXT,
        }
        if (
            parsed.intent not in email_flow_intents
            and not _email_confirm_yes()
            and not _is_no(parsed.normalized_text)
        ):
            state.pending_email_draft = None
            return None

        incoming_raw = " ".join((parsed.raw_text or "").split()).strip()
        incoming_normalized = " ".join((parsed.normalized_text or "").split()).strip()
        if parsed.intent in {IntentType.WRITE_REQUEST, IntentType.TYPE_TEXT} and parsed.query:
            incoming_raw = " ".join((parsed.query or "").split()).strip() or incoming_raw
            incoming_normalized = incoming_raw.lower()

        if _is_no(incoming_normalized) or incoming_normalized in {
            "cancel",
            "cancel email",
            "cancel sending email",
            "stop email",
        }:
            state.pending_email_draft = None
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.EMAIL_SEND,
                target=None,
                query=None,
                assistant_reply="Email cancelled.",
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=True,
                action_detail="email:cancelled",
            )

        if not draft.to_email:
            _, candidate_email = email_service.resolve_contact(incoming_raw or incoming_normalized)
            if not candidate_email:
                return CommandResponse(
                    raw_text=parsed.raw_text,
                    normalized_text=parsed.normalized_text,
                    intent=IntentType.EMAIL_SEND,
                    target=None,
                    query=None,
                    assistant_reply="Tell me a valid recipient email address.",
                    gesture_enabled=state.gesture_enabled,
                    action_executed=False,
                    action_success=False,
                    action_detail="email:await_recipient_email",
                )
            draft.to_email = candidate_email
            if draft.to_label:
                try:
                    email_service.upsert_contact(draft.to_label, candidate_email)
                except ValueError:
                    pass
            state.pending_email_draft = draft
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.EMAIL_SEND,
                target=None,
                query=None,
                assistant_reply=f"Saved. What should be the subject for the email {_pending_email_summary(draft)}?",
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=True,
                action_detail="email:recipient_saved",
            )

        if not draft.subject:
            subject_input = _clean_email_field_text(incoming_raw or incoming_normalized, "subject")
            if draft.awaiting_subject_details:
                combined_instruction = " ".join(
                    value
                    for value in [draft.subject_generation_request or "", subject_input]
                    if value
                ).strip()
                drafted_subject, follow_up, draft_error = _generate_email_field_with_llm(
                    field="subject",
                    draft=draft,
                    user_instruction=combined_instruction or subject_input,
                )
                if drafted_subject:
                    draft.subject = drafted_subject
                    draft.awaiting_subject_details = False
                    draft.subject_generation_request = None
                    state.pending_email_draft = draft
                    return CommandResponse(
                        raw_text=parsed.raw_text,
                        normalized_text=parsed.normalized_text,
                        intent=IntentType.EMAIL_SEND,
                        target=None,
                        query=None,
                        assistant_reply=(
                            f"Subject drafted: {drafted_subject}. Now tell me the email body."
                        ),
                        gesture_enabled=state.gesture_enabled,
                        action_executed=False,
                        action_success=True,
                        action_detail="email:subject_generated",
                    )
                if follow_up:
                    draft.awaiting_subject_details = True
                    draft.subject_generation_request = combined_instruction or subject_input
                    state.pending_email_draft = draft
                    return CommandResponse(
                        raw_text=parsed.raw_text,
                        normalized_text=parsed.normalized_text,
                        intent=IntentType.EMAIL_SEND,
                        target=None,
                        query=None,
                        assistant_reply=follow_up,
                        gesture_enabled=state.gesture_enabled,
                        action_executed=False,
                        action_success=False,
                        action_detail="email:subject_need_info",
                    )
                return CommandResponse(
                    raw_text=parsed.raw_text,
                    normalized_text=parsed.normalized_text,
                    intent=IntentType.EMAIL_SEND,
                    target=None,
                    query=None,
                    assistant_reply=draft_error or "I could not draft the subject. Please say the subject directly.",
                    gesture_enabled=state.gesture_enabled,
                    action_executed=False,
                    action_success=False,
                    action_detail="email:subject_generate_failed",
                )

            if not subject_input:
                return CommandResponse(
                    raw_text=parsed.raw_text,
                    normalized_text=parsed.normalized_text,
                    intent=IntentType.EMAIL_SEND,
                    target=None,
                    query=None,
                    assistant_reply=f"What should be the email subject for {_pending_email_summary(draft)}?",
                    gesture_enabled=state.gesture_enabled,
                    action_executed=False,
                    action_success=False,
                    action_detail="email:await_subject",
                )
            if _wants_ai_email_draft(subject_input, "subject"):
                drafted_subject, follow_up, draft_error = _generate_email_field_with_llm(
                    field="subject",
                    draft=draft,
                    user_instruction=subject_input,
                )
                if drafted_subject:
                    draft.subject = drafted_subject
                    draft.awaiting_subject_details = False
                    draft.subject_generation_request = None
                    state.pending_email_draft = draft
                    return CommandResponse(
                        raw_text=parsed.raw_text,
                        normalized_text=parsed.normalized_text,
                        intent=IntentType.EMAIL_SEND,
                        target=None,
                        query=None,
                        assistant_reply=(
                            f"Subject drafted: {drafted_subject}. Now tell me the email body."
                        ),
                        gesture_enabled=state.gesture_enabled,
                        action_executed=False,
                        action_success=True,
                        action_detail="email:subject_generated",
                    )
                if follow_up:
                    draft.awaiting_subject_details = True
                    draft.subject_generation_request = subject_input
                    state.pending_email_draft = draft
                    return CommandResponse(
                        raw_text=parsed.raw_text,
                        normalized_text=parsed.normalized_text,
                        intent=IntentType.EMAIL_SEND,
                        target=None,
                        query=None,
                        assistant_reply=follow_up,
                        gesture_enabled=state.gesture_enabled,
                        action_executed=False,
                        action_success=False,
                        action_detail="email:subject_need_info",
                    )
                return CommandResponse(
                    raw_text=parsed.raw_text,
                    normalized_text=parsed.normalized_text,
                    intent=IntentType.EMAIL_SEND,
                    target=None,
                    query=None,
                    assistant_reply=draft_error or "I could not draft the subject. Please say the subject directly.",
                    gesture_enabled=state.gesture_enabled,
                    action_executed=False,
                    action_success=False,
                    action_detail="email:subject_generate_failed",
                )

            draft.subject = subject_input
            draft.awaiting_subject_details = False
            draft.subject_generation_request = None
            state.pending_email_draft = draft
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.EMAIL_SEND,
                target=None,
                query=None,
                assistant_reply="Got it. Now tell me the email body.",
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=True,
                action_detail="email:await_body",
            )

        if not draft.body:
            body_input = _clean_email_field_text(incoming_raw or incoming_normalized, "body")
            if draft.awaiting_body_details:
                combined_instruction = " ".join(
                    value
                    for value in [draft.body_generation_request or "", body_input]
                    if value
                ).strip()
                drafted_body, follow_up, draft_error = _generate_email_field_with_llm(
                    field="body",
                    draft=draft,
                    user_instruction=combined_instruction or body_input,
                )
                if drafted_body:
                    draft.body = drafted_body
                    draft.awaiting_body_details = False
                    draft.body_generation_request = None
                    state.pending_email_draft = draft
                    return CommandResponse(
                        raw_text=parsed.raw_text,
                        normalized_text=parsed.normalized_text,
                        intent=IntentType.EMAIL_SEND,
                        target=None,
                        query=None,
                        assistant_reply=(
                            f"Ready to send email {_pending_email_summary(draft)}. "
                            f"Subject: {draft.subject}. Say yes to send or no to cancel."
                        ),
                        gesture_enabled=state.gesture_enabled,
                        action_executed=False,
                        action_success=True,
                        action_detail="email:await_confirm",
                    )
                if follow_up:
                    draft.awaiting_body_details = True
                    draft.body_generation_request = combined_instruction or body_input
                    state.pending_email_draft = draft
                    return CommandResponse(
                        raw_text=parsed.raw_text,
                        normalized_text=parsed.normalized_text,
                        intent=IntentType.EMAIL_SEND,
                        target=None,
                        query=None,
                        assistant_reply=follow_up,
                        gesture_enabled=state.gesture_enabled,
                        action_executed=False,
                        action_success=False,
                        action_detail="email:body_need_info",
                    )
                return CommandResponse(
                    raw_text=parsed.raw_text,
                    normalized_text=parsed.normalized_text,
                    intent=IntentType.EMAIL_SEND,
                    target=None,
                    query=None,
                    assistant_reply=draft_error or "I could not draft the body. Please say the body directly.",
                    gesture_enabled=state.gesture_enabled,
                    action_executed=False,
                    action_success=False,
                    action_detail="email:body_generate_failed",
                )

            if not body_input:
                return CommandResponse(
                    raw_text=parsed.raw_text,
                    normalized_text=parsed.normalized_text,
                    intent=IntentType.EMAIL_SEND,
                    target=None,
                    query=None,
                    assistant_reply=f"What should I write in the email body for {_pending_email_summary(draft)}?",
                    gesture_enabled=state.gesture_enabled,
                    action_executed=False,
                    action_success=False,
                    action_detail="email:await_body",
                )
            if _wants_ai_email_draft(body_input, "body"):
                drafted_body, follow_up, draft_error = _generate_email_field_with_llm(
                    field="body",
                    draft=draft,
                    user_instruction=body_input,
                )
                if drafted_body:
                    draft.body = drafted_body
                    draft.awaiting_body_details = False
                    draft.body_generation_request = None
                elif follow_up:
                    draft.awaiting_body_details = True
                    draft.body_generation_request = body_input
                    state.pending_email_draft = draft
                    return CommandResponse(
                        raw_text=parsed.raw_text,
                        normalized_text=parsed.normalized_text,
                        intent=IntentType.EMAIL_SEND,
                        target=None,
                        query=None,
                        assistant_reply=follow_up,
                        gesture_enabled=state.gesture_enabled,
                        action_executed=False,
                        action_success=False,
                        action_detail="email:body_need_info",
                    )
                else:
                    return CommandResponse(
                        raw_text=parsed.raw_text,
                        normalized_text=parsed.normalized_text,
                        intent=IntentType.EMAIL_SEND,
                        target=None,
                        query=None,
                        assistant_reply=draft_error or "I could not draft the body. Please say the body directly.",
                        gesture_enabled=state.gesture_enabled,
                        action_executed=False,
                        action_success=False,
                        action_detail="email:body_generate_failed",
                    )
            else:
                draft.body = body_input
                draft.awaiting_body_details = False
                draft.body_generation_request = None
            state.pending_email_draft = draft
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.EMAIL_SEND,
                target=None,
                query=None,
                assistant_reply=(
                    f"Ready to send email {_pending_email_summary(draft)}. "
                    f"Subject: {draft.subject}. Say yes to send or no to cancel."
                ),
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=True,
                action_detail="email:await_confirm",
            )

        if not _email_confirm_yes():
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.EMAIL_SEND,
                target=None,
                query=None,
                assistant_reply="Please say yes to send the email or no to cancel.",
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=False,
                action_detail="email:await_confirm",
            )

        state.pending_email_draft = None
        if action_executor.dry_run:
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.EMAIL_SEND,
                target=None,
                query=None,
                assistant_reply=(
                    f"Dry run: would send email to {draft.to_email} with subject '{draft.subject}'."
                ),
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=True,
                action_detail="email:dry_run",
            )

        ok, note = email_service.send_email(
            to_email=draft.to_email,
            subject=draft.subject or "",
            body=draft.body or "",
        )
        return CommandResponse(
            raw_text=parsed.raw_text,
            normalized_text=parsed.normalized_text,
            intent=IntentType.EMAIL_SEND,
            target=None,
            query=None,
            assistant_reply=note,
            gesture_enabled=state.gesture_enabled,
            action_executed=False,
            action_success=ok,
            action_detail="email:send",
        )

    def _start_email_draft(target_selector: str) -> tuple[str, bool, str]:
        label, recipient_email = email_service.resolve_contact(target_selector)
        if not recipient_email:
            contact_hint = label or target_selector
            state.pending_email_draft = PendingEmailDraft(
                to_label=contact_hint,
                to_email="",
            )
            return (
                f"I do not have '{contact_hint}' saved yet. Tell me the email address and I will save it.",
                True,
                "email:await_recipient_email",
            )
        state.pending_email_draft = PendingEmailDraft(
            to_label=label,
            to_email=recipient_email,
        )
        summary = _pending_email_summary(state.pending_email_draft)
        return (
            f"Sure. What should be the subject for the email {summary}?",
            True,
            "email:await_subject",
        )

    def _parse_number_words(raw: str) -> int | None:
        value = " ".join((raw or "").lower().replace("-", " ").split())
        if not value:
            return None
        if value.isdigit():
            return int(value)
        units = {
            "zero": 0,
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
            "eleven": 11,
            "twelve": 12,
            "thirteen": 13,
            "fourteen": 14,
            "fifteen": 15,
            "sixteen": 16,
            "seventeen": 17,
            "eighteen": 18,
            "nineteen": 19,
        }
        tens = {
            "twenty": 20,
            "thirty": 30,
            "forty": 40,
            "fifty": 50,
            "sixty": 60,
            "seventy": 70,
            "eighty": 80,
            "ninety": 90,
        }
        tokens = value.split()
        if not tokens:
            return None
        total = 0
        current = 0
        for token in tokens:
            if token in units:
                current += units[token]
                continue
            if token in tens:
                current += tens[token]
                continue
            if token == "hundred":
                current = max(1, current) * 100
                continue
            if token == "thousand":
                current = max(1, current) * 1000
                total += current
                current = 0
                continue
            return None
        return total + current

    def _parse_reminder_time(raw: str) -> tuple[datetime | None, str | None]:
        compact = " ".join((raw or "").lower().split())
        rel_match = re.match(
            r"^(?P<num>[a-z0-9\-\s]{1,30})\s*(?P<unit>seconds?|second|minutes?|minute|hours?|hour)$",
            compact,
        )
        if rel_match:
            value = _parse_number_words(rel_match.group("num"))
            unit = rel_match.group("unit")
            if value is None or value <= 0:
                return None, "I could not understand the reminder duration."
            if value > 10080:
                return None, "That reminder is too far in the future."
            if unit.startswith("second"):
                delta = timedelta(seconds=value)
            elif unit.startswith("minute"):
                delta = timedelta(minutes=value)
            else:
                delta = timedelta(hours=value)
            return datetime.now(timezone.utc) + delta, None

        absolute = re.match(
            r"^(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)?$",
            compact,
            flags=re.IGNORECASE,
        )
        if not absolute:
            return None, "Tell me a reminder time like 'in 10 minutes' or 'at 6:30 pm'."

        hour = int(absolute.group("hour"))
        minute = int(absolute.group("minute") or 0)
        ampm = (absolute.group("ampm") or "").lower()
        if minute < 0 or minute > 59:
            return None, "Minute must be between 0 and 59."
        if ampm:
            if hour < 1 or hour > 12:
                return None, "Hour must be 1 to 12 for am/pm times."
            if ampm == "pm" and hour != 12:
                hour += 12
            if ampm == "am" and hour == 12:
                hour = 0
        elif hour < 0 or hour > 23:
            return None, "Hour must be between 0 and 23."

        now_local = datetime.now().astimezone()
        candidate_local = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate_local <= now_local + timedelta(seconds=2):
            candidate_local += timedelta(days=1)
        return candidate_local.astimezone(timezone.utc), None

    def _parse_reminder_request(text: str) -> tuple[datetime | None, str | None, str | None]:
        compact = re.sub(r"[^a-z0-9:\s]", " ", (text or "").lower())
        compact = " ".join(compact.split())
        if not compact:
            return None, None, "Tell me what reminder to set."

        patterns = (
            r"^remind me to (?P<message>.+?) (?:in|after) (?P<time>.+)$",
            r"^remind me to (?P<message>.+?) at (?P<time>.+)$",
            r"^set reminder (?:in|after) (?P<time>.+?) to (?P<message>.+)$",
            r"^set reminder at (?P<time>.+?) to (?P<message>.+)$",
            r"^reminder (?:in|after) (?P<time>.+?) to (?P<message>.+)$",
            r"^reminder at (?P<time>.+?) to (?P<message>.+)$",
        )
        for pattern in patterns:
            match = re.match(pattern, compact, flags=re.IGNORECASE)
            if not match:
                continue
            message = (match.group("message") or "").strip(" ,.")
            time_text = (match.group("time") or "").strip(" ,.")
            if not message:
                return None, None, "Tell me what to remind you about."
            when_utc, error = _parse_reminder_time(time_text)
            if when_utc is None:
                return None, None, error
            return when_utc, message, None
        return None, None, "Use: remind me to <message> in 10 minutes."

    def _format_reminder_local(when_utc: datetime) -> str:
        local_when = when_utc.astimezone()
        now_local = datetime.now().astimezone()
        if local_when.date() == now_local.date():
            return local_when.strftime("%I:%M %p").lstrip("0")
        if local_when.date() == (now_local + timedelta(days=1)).date():
            return f"tomorrow at {local_when.strftime('%I:%M %p').lstrip('0')}"
        return local_when.strftime("%b %d at %I:%M %p").replace(" 0", " ")

    def _set_reminder_from_request(text: str) -> tuple[str, bool, str | None]:
        when_utc, message, error = _parse_reminder_request(text)
        if when_utc is None or not message:
            return error or "Could not set reminder.", False, "reminder:invalid"
        item = reminder_service.add_reminder(message=message, remind_at_utc=when_utc)
        friendly = _format_reminder_local(item.remind_at_utc)
        return (
            f"Reminder set for {friendly}: {item.message}.",
            True,
            f"reminder:set; id={item.reminder_id}",
        )

    def _todo_to_model(item) -> TodoItemModel:
        return TodoItemModel(
            task_id=item.task_id,
            text=item.text,
            created_at_utc=item.created_at_utc,
            done=item.done,
            done_at_utc=item.done_at_utc,
        )

    def _reminder_to_model(item) -> ReminderItemModel:
        now_utc = datetime.now(timezone.utc)
        return ReminderItemModel(
            reminder_id=item.reminder_id,
            message=item.message,
            remind_at_utc=item.remind_at_utc,
            created_at_utc=item.created_at_utc,
            status=item.status,
            spoken_at_utc=item.spoken_at_utc,
            remind_at_local=_format_reminder_local(item.remind_at_utc),
            seconds_remaining=max(0, int((item.remind_at_utc - now_utc).total_seconds())),
        )

    def _extract_word_limit(text: str) -> int | None:
        lowered = text.lower()
        patterns = (
            r"\bwithin\s+(\d{1,4})\s+words?\b",
            r"\bunder\s+(\d{1,4})\s+words?\b",
            r"\b(\d{1,4})\s+words?\b",
        )
        for pattern in patterns:
            match = re.search(pattern, lowered)
            if match:
                return max(1, min(4000, int(match.group(1))))
        return None

    def _cleanup_generated_text(text: str) -> str:
        cleaned = text.strip()
        cleaned = re.sub(r"^```[a-zA-Z0-9_+-]*\n", "", cleaned)
        cleaned = re.sub(r"\n```$", "", cleaned)
        return cleaned.strip()

    def _is_code_request(text: str) -> bool:
        markers = ("python", "javascript", "java", "c++", "cpp", "function", "class", "code", "program")
        lowered = text.lower()
        return any(marker in lowered for marker in markers)

    def _trim_to_word_limit(text: str, limit: int) -> str:
        words = re.findall(r"\S+", text)
        if len(words) <= limit:
            return text
        return " ".join(words[:limit]).strip()

    def _chunk_for_typing(text: str, is_code: bool) -> list[str]:
        if not text:
            return []
        # Smaller chunks make stop-writing interruption feel immediate while typing.
        if is_code:
            max_len = 48
            chunks: list[str] = []
            for line in text.splitlines(keepends=True) or [text]:
                if len(line) <= max_len:
                    chunks.append(line)
                    continue
                start = 0
                while start < len(line):
                    chunks.append(line[start : start + max_len])
                    start += max_len
            return chunks
        max_len = 72
        chunks = []
        current = ""
        for token in re.findall(r"\S+\s*", text):
            candidate = f"{current}{token}" if current else token
            if len(candidate) <= max_len:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = token
        if current:
            chunks.append(current)
        return chunks or [text]

    def _is_direct_interrupt_command(text: str) -> bool:
        parsed = intent_router.parse(text)
        if parsed.intent in {
            IntentType.STOP_WRITING,
            IntentType.ALARM_STOP,
            IntentType.ALARM_CANCEL,
        }:
            return True
        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        return compact in {
            "stop",
            "stop now",
            "stop it",
            "cancel",
            "cancel it",
            "cancel writing",
            "stop writing",
            "stop typing",
            "stop generating",
            "stop talking",
            "stop speaking",
        }

    def _looks_like_alarm_control_phrase(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
        compact = " ".join(compact.split())
        if not compact:
            return False
        if compact in {
            "stop",
            "stop now",
            "stop it",
            "alarm off",
            "stop alarm",
            "stop the alarm",
            "dismiss alarm",
            "silence alarm",
            "cancel alarm",
            "cancel the alarm",
        }:
            return True
        if "alarm" in compact and re.search(
            r"\b(stop|dismiss|silence|cancel|off|turn off)\b",
            compact,
        ):
            return True
        if "alarm" not in compact and re.search(r"\b(stop|cancel)\b", compact):
            return True
        return False

    def _is_generic_write_request(text: str) -> bool:
        lowered = " ".join((text or "").lower().split())
        generic_patterns = (
            r"^(a|an)?\s*message\s*(for me)?$",
            r"^(a|an)?\s*write\s*(for me)?$",
            r"^(a|an)?\s*text\s*(for me)?$",
            r"^message for me$",
            r"^write a message$",
            r"^write message$",
            r"^write something$",
            r"^can you write a message$",
        )
        if any(re.match(pattern, lowered) for pattern in generic_patterns):
            return True
        if "message for me" in lowered and len(lowered.split()) <= 6:
            return True
        return False

    def _is_profile_write_request(text: str) -> bool:
        lowered = " ".join((text or "").lower().split())
        patterns = (
            r"\babout me\b",
            r"\babout myself\b",
            r"\bmy profile\b",
            r"\bprofile summary\b",
            r"\bmy bio\b",
            r"\bbiography about me\b",
            r"\bintroduce me\b",
            r"\bwho am i\b",
            r"\bwrite .*about me\b",
            r"\bwrite .*about myself\b",
            r"\bsummary of me\b",
            r"\bdescribe me\b",
        )
        return any(re.search(pattern, lowered) for pattern in patterns)

    def _append_turn(role: str, text: str) -> None:
        clean = " ".join((text or "").split()).strip()
        if not clean:
            return
        if len(clean) > 280:
            clean = clean[:280].rstrip() + "..."
        state.recent_turns.append((role, clean))
        max_turns = 12
        if len(state.recent_turns) > max_turns:
            del state.recent_turns[:-max_turns]

    def _recent_turns_text(max_items: int = 8) -> str:
        if not state.recent_turns:
            return ""
        window = state.recent_turns[-max_items:]
        rows: list[str] = []
        for role, text in window:
            label = "User" if role == "user" else "Danny"
            rows.append(f"{label}: {text}")
        return "\n".join(rows)

    def _effective_reply_style(user_text: str, voice_mode: bool) -> str:
        prefs = preferences_service.get()
        configured = prefs.reply_style
        if configured in {"short", "balanced", "detailed"}:
            return configured
        lowered = " ".join((user_text or "").lower().split())
        if any(
            token in lowered
            for token in ("brief", "short", "quick", "one line", "in short", "summary")
        ):
            return "short"
        if any(
            token in lowered
            for token in ("explain", "detail", "detailed", "deep", "step by step", "why", "how")
        ):
            return "detailed"
        if voice_mode and len(lowered.split()) <= 10:
            return "short"
        return "balanced"

    def _build_llm_prompt(user_text: str, voice_mode: bool) -> str:
        facts = memory_service.prompt_context(max_items=12)
        short_context = _recent_turns_text(max_items=8)
        reply_style = _effective_reply_style(user_text, voice_mode)
        if reply_style == "short":
            style = "Answer naturally in 1 to 3 short sentences."
        elif reply_style == "detailed":
            style = "Answer clearly with useful detail in 5 to 8 sentences."
        else:
            style = "Answer clearly and naturally in 3 to 5 sentences."
        return (
            "You are Danny, a local voice assistant.\n"
            "Identity rules: You are Danny. The user is Eusha.\n"
            "Never claim you are Eusha.\n"
            "Never say 'you can call me Eusha'.\n"
            "If asked about yourself, introduce as Danny, a local voice assistant.\n"
            "Do not answer with generic lines like 'I am an AI language model'.\n"
            "Do not pretend you have a physical location.\n"
            "Do not mention Dhaka, Bangladesh, or any location unless user asks location/profile.\n"
            "Never claim you opened/played/sent something unless action execution already happened.\n"
            "If asked who made/created/developed/trained you, answer exactly: "
            "'I was developed by Eusha.'\n"
            "If user asks to control apps/windows/device actions, do not say you cannot access apps.\n"
            "If command target is unclear, ask one short clarifying question.\n"
            f"{style}\n\n"
            "Saved facts:\n"
            f"{facts or '- none'}\n\n"
            "Recent conversation:\n"
            f"{short_context or '- none'}\n\n"
            f"User message:\n{user_text}"
        )

    def _extract_json_object(raw_text: str) -> dict[str, object] | None:
        if not raw_text:
            return None
        compact = raw_text.strip()
        if compact.startswith("```"):
            compact = re.sub(r"^```(?:json)?\s*", "", compact, flags=re.IGNORECASE)
            compact = re.sub(r"\s*```$", "", compact)
        start = compact.find("{")
        end = compact.rfind("}")
        if start < 0 or end <= start:
            return None
        candidate = compact[start : end + 1].strip()
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        return parsed

    def _looks_like_action_request(text: str) -> bool:
        compact = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
        compact = " ".join(compact.split())
        if not compact:
            return False
        keywords = {
            "open",
            "search",
            "play",
            "pause",
            "scroll",
            "volume",
            "mute",
            "unmute",
            "type",
            "write",
            "send",
            "email",
            "mail",
            "window",
            "snap",
            "click",
            "alarm",
            "remind",
            "reminder",
            "task",
            "todo",
            "gesture",
            "sleep",
            "wake",
            "backspace",
            "undo",
            "delete",
            "clear",
            "time",
            "skill",
            "skills",
            "weather",
            "mood",
            "emotion",
            "jacket",
            "wear",
            "youtube",
            "spotify",
            "google",
            "facebook",
            "instagram",
            "docs",
            "gmail",
            "inbox",
        }
        return any(token in keywords for token in compact.split())

    def _intent_from_llm_label(label: str) -> IntentType | None:
        normalized = " ".join((label or "").lower().replace("-", "_").split())
        normalized = normalized.replace(" ", "_")
        aliases = {
            "open_app": IntentType.OPEN,
            "open_site": IntentType.OPEN,
            "open_website": IntentType.OPEN,
            "open_browser": IntentType.OPEN,
            "browse": IntentType.SEARCH_WEB,
            "web_search": IntentType.SEARCH_WEB,
            "google_search": IntentType.SEARCH_WEB,
            "youtube_search": IntentType.SEARCH_YOUTUBE,
            "youtube_play": IntentType.PLAY_YOUTUBE,
            "spotify_play": IntentType.PLAY_SPOTIFY,
            "window": IntentType.WINDOW_MANAGE,
            "window_snap": IntentType.WINDOW_MANAGE,
            "set_volume": IntentType.VOLUME_SET,
            "volume": IntentType.VOLUME_SET,
            "mute_volume": IntentType.VOLUME_MUTE,
            "unmute_volume": IntentType.VOLUME_UNMUTE,
            "set_alarm": IntentType.ALARM_SET,
            "cancel_alarm": IntentType.ALARM_CANCEL,
            "stop_alarm": IntentType.ALARM_STOP,
            "create_skill": IntentType.SKILL_GENERATE,
            "generate_skill": IntentType.SKILL_GENERATE,
            "install_skill": IntentType.SKILL_INSTALL,
            "list_skills": IntentType.SKILL_LIST,
            "remove_skill": IntentType.SKILL_REMOVE,
            "reload_skills": IntentType.SKILL_RELOAD,
            "set_reminder": IntentType.REMINDER_SET,
            "list_reminders": IntentType.REMINDER_LIST,
            "cancel_reminder": IntentType.REMINDER_CANCEL,
            "add_task": IntentType.TODO_ADD,
            "list_tasks": IntentType.TODO_LIST,
            "complete_task": IntentType.TODO_DONE,
            "remove_task": IntentType.TODO_REMOVE,
            "clear_tasks": IntentType.TODO_CLEAR,
            "enable_gesture": IntentType.GESTURE_ON,
            "disable_gesture": IntentType.GESTURE_OFF,
            "ask_time": IntentType.TIME_QUERY,
            "current_time": IntentType.TIME_QUERY,
            "weather": IntentType.WEATHER_QUERY,
            "weather_query": IntentType.WEATHER_QUERY,
            "mood_check": IntentType.EMOTION_CHECK,
            "emotion_check": IntentType.EMOTION_CHECK,
        }
        if normalized in aliases:
            return aliases[normalized]
        try:
            return IntentType(normalized)
        except ValueError:
            return None

    def _build_command_parse_prompt(user_text: str) -> str:
        allowed = [
            IntentType.OPEN.value,
            IntentType.OPEN_INBOX.value,
            IntentType.SEARCH_WEB.value,
            IntentType.SEARCH_YOUTUBE.value,
            IntentType.PLAY_YOUTUBE.value,
            IntentType.PLAY_SPOTIFY.value,
            IntentType.PAUSE_MEDIA.value,
            IntentType.WINDOW_MANAGE.value,
            IntentType.SCROLL_UP.value,
            IntentType.SCROLL_DOWN.value,
            IntentType.CLICK_TARGET.value,
            IntentType.VOLUME_UP.value,
            IntentType.VOLUME_DOWN.value,
            IntentType.VOLUME_SET.value,
            IntentType.VOLUME_MUTE.value,
            IntentType.VOLUME_UNMUTE.value,
            IntentType.TYPE_TEXT.value,
            IntentType.WRITE_REQUEST.value,
            IntentType.SEND.value,
            IntentType.BACKSPACE.value,
            IntentType.UNDO.value,
            IntentType.DELETE_WORD.value,
            IntentType.CLEAR_EVERYTHING.value,
            IntentType.EMAIL_SEND.value,
            IntentType.TODO_ADD.value,
            IntentType.TODO_LIST.value,
            IntentType.TODO_DONE.value,
            IntentType.TODO_REMOVE.value,
            IntentType.TODO_CLEAR.value,
            IntentType.REMINDER_SET.value,
            IntentType.REMINDER_LIST.value,
            IntentType.REMINDER_CANCEL.value,
            IntentType.ALARM_SET.value,
            IntentType.ALARM_CANCEL.value,
            IntentType.ALARM_STOP.value,
            IntentType.SKILL_GENERATE.value,
            IntentType.SKILL_INSTALL.value,
            IntentType.SKILL_LIST.value,
            IntentType.SKILL_REMOVE.value,
            IntentType.SKILL_RELOAD.value,
            IntentType.GESTURE_ON.value,
            IntentType.GESTURE_OFF.value,
            IntentType.SLEEP.value,
            IntentType.WAKE.value,
            IntentType.TIME_QUERY.value,
            IntentType.WEATHER_QUERY.value,
            IntentType.EMOTION_CHECK.value,
        ]
        known_sites = sorted(config.site_aliases.keys())
        known_apps = sorted(action_executor.list_app_shortcuts().keys())
        known_skills = sorted(item.slug for item in skill_registry.list_installed())
        return (
            "You convert user text into a command intent JSON.\n"
            "Return exactly one JSON object and nothing else.\n"
            "If this is not a device/app command, set mode='chat'.\n"
            "JSON schema:\n"
            '{"mode":"command|chat","intent":"<intent_or_empty>","target":"<optional>","query":"<optional>","confidence":0.0}\n'
            f"Allowed intents: {', '.join(allowed)}\n"
            f"Known site targets: {', '.join(known_sites) if known_sites else 'none'}\n"
            f"Known app targets: {', '.join(known_apps) if known_apps else 'none'}\n"
            f"Installed skill slugs: {', '.join(known_skills) if known_skills else 'none'}\n"
            "For OPEN intents, prefer a known target if user gives a description.\n"
            "Example: 'f logo by meta' -> intent=open, target=facebook.\n"
            "Example: 'window left sided' -> intent=window_manage, query='snap window left'.\n"
            "Example: 'could you search google for lofi music' -> intent=search_web, query='lofi music'.\n"
            "Example: 'create skill weather jacket that checks if I need a jacket' -> "
            "intent=skill_generate, query='weather jacket|||checks if I need a jacket'.\n"
            "Example: 'what is the weather in new york' -> intent=weather_query, query='what is the weather in new york'.\n"
            "Example: 'what is my mood' -> intent=emotion_check, query='what is my mood'.\n"
            "Example: 'tell me a joke' -> mode=chat.\n"
            "Use target for app/site/person target names.\n"
            "Use query for free text payload (search text, window operation phrase, email phrase, etc).\n"
            "Confidence is 0..1.\n"
            f"User text: {user_text}"
        )

    def _try_llm_route_command(
        parsed_unknown: ParsedIntent,
        voice_mode: bool,
    ) -> ParsedIntent | None:
        if not llm_adapter.enabled:
            return None
        text = (parsed_unknown.normalized_text or "").strip()
        if not text or not _looks_like_action_request(text):
            return None
        lock_timeout = 0.35 if voice_mode else 0.1
        if not llm_lock.acquire(timeout=lock_timeout):
            return None
        try:
            llm_options = {
                "num_predict": 120,
                "num_ctx": min(int(config.llm_num_ctx), 512),
                "temperature": 0.0,
            }
            result = llm_adapter.generate(
                _build_command_parse_prompt(text),
                options_override=llm_options,
            )
        finally:
            llm_lock.release()
        if not result.success:
            return None
        payload = _extract_json_object(result.text)
        if payload is None:
            return None

        mode = str(payload.get("mode", "")).strip().lower()
        is_command = bool(payload.get("is_command", False))
        if mode != "command" and not is_command:
            return None

        intent_label = str(payload.get("intent", "")).strip()
        intent = _intent_from_llm_label(intent_label)
        if intent is None:
            return None

        confidence_raw = payload.get("confidence", 0.0)
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.0
        high_risk_intents = {
            IntentType.CLEAR_EVERYTHING,
            IntentType.DELETE_WORD,
            IntentType.TYPE_TEXT,
            IntentType.SEND,
        }
        min_confidence = 0.72 if intent in high_risk_intents else 0.58
        if confidence < min_confidence:
            return None

        target = " ".join(str(payload.get("target", "")).split()).strip(" ,.")
        query = " ".join(str(payload.get("query", "")).split()).strip()
        if intent == IntentType.OPEN and not target and query:
            target = query
        if intent == IntentType.OPEN:
            candidate_phrase = target or query or text
            suggested_target = action_executor.suggest_open_target(candidate_phrase)
            if suggested_target:
                target = suggested_target

        intents_needing_phrase = {
            IntentType.WINDOW_MANAGE,
            IntentType.EMAIL_SEND,
            IntentType.REMINDER_SET,
            IntentType.REMINDER_CANCEL,
            IntentType.ALARM_SET,
            IntentType.TODO_ADD,
            IntentType.TODO_DONE,
            IntentType.TODO_REMOVE,
            IntentType.TODO_CLEAR,
            IntentType.SEARCH_WEB,
            IntentType.SEARCH_YOUTUBE,
            IntentType.PLAY_YOUTUBE,
            IntentType.PLAY_SPOTIFY,
            IntentType.TYPE_TEXT,
            IntentType.WRITE_REQUEST,
            IntentType.CLICK_TARGET,
            IntentType.DELETE_WORD,
            IntentType.SKILL_GENERATE,
            IntentType.SKILL_INSTALL,
            IntentType.SKILL_REMOVE,
            IntentType.WEATHER_QUERY,
            IntentType.EMOTION_CHECK,
        }
        if intent in intents_needing_phrase and not query:
            query = text

        target_value = target or None
        query_value = query or None
        if intent == IntentType.OPEN and not target_value and not query_value:
            return None
        if intent == IntentType.SEND and not re.search(r"\b(send|submit|enter)\b", text):
            return None
        if intent == IntentType.VOLUME_SET and not re.search(r"\d", query_value or text):
            return None
        return ParsedIntent(
            raw_text=parsed_unknown.raw_text,
            normalized_text=parsed_unknown.normalized_text,
            intent=intent,
            target=target_value,
            query=query_value,
        )

    def _looks_like_info_question(text: str) -> bool:
        compact = " ".join((text or "").lower().split())
        if not compact:
            return False
        patterns = (
            r"^what is\b",
            r"^who is\b",
            r"^tell me about\b",
            r"^explain\b",
            r"^how does\b",
            r"^why\b",
        )
        return any(re.search(pattern, compact) for pattern in patterns)

    def _try_heuristic_route_command(parsed_unknown: ParsedIntent) -> ParsedIntent | None:
        text = " ".join((parsed_unknown.normalized_text or "").split()).strip()
        if not text:
            return None
        if _looks_like_info_question(text):
            return None

        compact = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        compact = " ".join(compact.split())
        if not compact:
            return None

        if "window" in compact and ("left" in compact or "right" in compact):
            side = "left" if "left" in compact else "right"
            return ParsedIntent(
                raw_text=parsed_unknown.raw_text,
                normalized_text=parsed_unknown.normalized_text,
                intent=IntentType.WINDOW_MANAGE,
                query=f"snap window {side}",
            )

        open_verb = bool(
            re.search(
                r"\b(open|launch|start|access|go to|goto|bring up|pull up|take me to)\b",
                compact,
            )
        )
        pronoun_open = bool(
            re.search(r"\bopen\s+(it|that|this|that thing|this thing|that one|this one)\b", compact)
        )
        suggested_target = action_executor.suggest_open_target(compact)
        if open_verb and suggested_target:
            return ParsedIntent(
                raw_text=parsed_unknown.raw_text,
                normalized_text=parsed_unknown.normalized_text,
                intent=IntentType.OPEN,
                target=suggested_target,
            )
        if pronoun_open:
            return ParsedIntent(
                raw_text=parsed_unknown.raw_text,
                normalized_text=parsed_unknown.normalized_text,
                intent=IntentType.OPEN,
                target="it",
            )
        return None

    def _normalize_compare_text(text: str) -> str:
        lowered = (text or "").lower()
        lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
        return " ".join(lowered.split())

    def _is_probable_tts_echo(heard_text: str, now: datetime) -> bool:
        heard = _normalize_compare_text(heard_text)
        if not heard:
            return True
        heard_tokens = heard.split()
        if any(token in {"danny", "stop", "sleep", "wake"} for token in heard_tokens):
            return False
        if len(heard_tokens) == 1 and heard_tokens[0] in {"uh", "um", "hmm", "mm"}:
            return True

        if not state.last_tts_text or not state.last_tts_started_at:
            return False
        age_seconds = (now - state.last_tts_started_at).total_seconds()
        if age_seconds < 0 or age_seconds > 10:
            return False

        spoken = _normalize_compare_text(state.last_tts_text)
        if not spoken:
            return False

        # Guard against instant mic loopback right after playback starts.
        if age_seconds < 0.45 and len(heard_tokens) <= 8:
            return True

        if heard in spoken:
            return True
        similarity = SequenceMatcher(None, heard, spoken).ratio()
        if similarity >= 0.72:
            return True
        spoken_tokens = set(spoken.split())
        overlap = len(set(heard_tokens) & spoken_tokens) / max(1, len(set(heard_tokens)))
        if overlap >= 0.8 and len(heard_tokens) <= 10:
            return True
        return False

    def _queue_write_job(write_request: str) -> tuple[str, bool, str]:
        with write_lock:
            if state.writing_in_progress or state.writing_generation_in_progress:
                return (
                    "I am already writing. Say stop writing first if you want to interrupt.",
                    False,
                    "write:already_in_progress",
                )
            state.writing_generation_in_progress = True
            state.write_cancel_requested = False
            state.write_stop_requested = False

        def worker() -> None:
            try:
                if not llm_adapter.enabled:
                    return
                if not llm_lock.acquire(blocking=False):
                    return
                try:
                    is_code = _is_code_request(write_request)
                    word_limit = _extract_word_limit(write_request)
                    profile_request = _is_profile_write_request(write_request)
                    saved_facts = memory_service.prompt_context(max_items=24)
                    style = (
                        "Return only code with correct indentation and newlines. "
                        "No markdown fences."
                        if is_code
                        else "Return plain text only with no markdown."
                    )
                    profile_guard = (
                        "If the user asks about their own profile/bio/about-me, "
                        "use only the saved facts. Do not invent missing details."
                        if profile_request
                        else "Use saved facts only when relevant and do not invent personal details."
                    )
                    prompt = (
                        "You are writing text that will be typed in an editor.\n"
                        f"{style}\n"
                        f"{profile_guard}\n"
                        "Saved facts:\n"
                        f"{saved_facts or '- none'}\n"
                        f"User request: {write_request}"
                    )
                    options_override: dict[str, object] = {}
                    if word_limit is not None:
                        options_override["num_predict"] = max(
                            int(config.llm_num_predict),
                            min(4096, int(word_limit * 3)),
                        )
                    llm_result = llm_adapter.generate(prompt, options_override=options_override)
                finally:
                    llm_lock.release()
                if not llm_result.success:
                    return
                generated = _cleanup_generated_text(llm_result.text)
                if not generated:
                    return
                if word_limit:
                    generated = _trim_to_word_limit(generated, word_limit)

                with write_lock:
                    if state.write_cancel_requested:
                        state.write_cancel_requested = False
                        return
                    state.writing_in_progress = True
                    state.write_stop_requested = False

                for chunk in _chunk_for_typing(generated, is_code=is_code):
                    with write_lock:
                        if state.write_stop_requested or state.write_cancel_requested:
                            break
                    action_executor.type_text(chunk)
                    time.sleep(0.015)
            finally:
                with write_lock:
                    state.writing_in_progress = False
                    state.writing_generation_in_progress = False
                    state.write_stop_requested = False
                    state.write_cancel_requested = False

        Thread(target=worker, daemon=True).start()
        return (
            "Okay. I am generating now and will start typing soon. Say stop writing to cancel.",
            True,
            "write:queued",
        )

    def _resolve_pending_confirmation(parsed: ParsedIntent) -> CommandResponse | None:
        pending = state.pending_confirmation
        if pending is None:
            return None
        is_yes = _is_yes(parsed.normalized_text) or _is_yes(parsed.raw_text)
        is_no = _is_no(parsed.normalized_text) or _is_no(parsed.raw_text)
        if (
            parsed.intent != IntentType.UNKNOWN
            and not is_yes
            and not is_no
        ):
            # User issued a fresh command instead of yes/no.
            state.pending_confirmation = None
            return None
        if is_no:
            state.pending_confirmation = None
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.UNKNOWN,
                target=None,
                query=None,
                assistant_reply="Cancelled.",
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=True,
                action_detail="confirm:cancelled",
            )
        if not is_yes:
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.UNKNOWN,
                target=None,
                query=None,
                assistant_reply="Please say yes to confirm or no to cancel.",
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=False,
                action_detail="confirm:awaiting_yes_no",
            )
        state.pending_confirmation = None
        confirmed = ParsedIntent(
            raw_text=pending.raw_text,
            normalized_text=pending.normalized_text,
            intent=pending.intent,
            target=pending.target,
            query=pending.query,
        )
        result = action_executor.execute(confirmed)
        return CommandResponse(
            raw_text=parsed.raw_text,
            normalized_text=parsed.normalized_text,
            intent=confirmed.intent,
            target=confirmed.target,
            query=confirmed.query,
            assistant_reply=result.message,
            gesture_enabled=state.gesture_enabled,
            action_executed=result.executed,
            action_success=result.success,
            action_detail="confirm:executed",
        )

    def _resolve_pending_skill_install(parsed: ParsedIntent) -> CommandResponse | None:
        pending = state.pending_skill_install
        if pending is None:
            return None
        is_yes = _is_yes(parsed.normalized_text) or _is_yes(parsed.raw_text)
        is_no = _is_no(parsed.normalized_text) or _is_no(parsed.raw_text)
        if parsed.intent == IntentType.SKILL_INSTALL and parsed.query:
            state.pending_skill_install = None
            return None
        if (
            parsed.intent != IntentType.UNKNOWN
            and not is_yes
            and not is_no
        ):
            state.pending_skill_install = None
            return None
        if is_no:
            state.pending_skill_install = None
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.SKILL_INSTALL,
                target=None,
                query=pending.skill_id,
                assistant_reply="Skill install cancelled.",
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=True,
                action_detail="skill:install_cancelled",
            )
        if not is_yes:
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.SKILL_INSTALL,
                target=None,
                query=pending.skill_id,
                assistant_reply="Please say yes to install or no to cancel.",
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=False,
                action_detail="skill:await_confirm",
            )
        state.pending_skill_install = None
        try:
            installed = skill_registry.install_pending(pending.skill_id)
        except ValueError as exc:
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.SKILL_INSTALL,
                target=None,
                query=pending.skill_id,
                assistant_reply=str(exc),
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=False,
                action_detail="skill:install_error",
            )
        loaded_count, reload_errors = skill_registry.reload()
        if reload_errors:
            state.last_skill_verifier_status = "; ".join(reload_errors[:2])
        else:
            state.last_skill_verifier_status = f"Loaded {loaded_count} skill(s)."
        return CommandResponse(
            raw_text=parsed.raw_text,
            normalized_text=parsed.normalized_text,
            intent=IntentType.SKILL_INSTALL,
            target=None,
            query=installed.skill_id,
            assistant_reply=f"Installed skill {installed.name}.",
            gesture_enabled=state.gesture_enabled,
            action_executed=False,
            action_success=True,
            action_detail="skill:installed",
        )

    def execute_command_text(command_text: str, voice_mode: bool = False) -> CommandResponse:
        original_text = command_text or ""
        raw_parsed = intent_router.parse(original_text)
        if raw_parsed.intent in {
            IntentType.CORRECTION_ADD,
            IntentType.CORRECTION_REMOVE,
            IntentType.CORRECTION_LIST,
        }:
            parsed = raw_parsed
        else:
            corrected_text = preferences_service.apply_input_corrections(original_text)
            parsed = intent_router.parse(corrected_text)
        parsed.raw_text = original_text
        pending_skill_install_response = _resolve_pending_skill_install(parsed)
        if pending_skill_install_response is not None:
            if parsed.normalized_text:
                _append_turn("user", parsed.normalized_text)
            if pending_skill_install_response.assistant_reply:
                _append_turn("assistant", pending_skill_install_response.assistant_reply)
            return pending_skill_install_response
        pending_response = _resolve_pending_confirmation(parsed)
        if pending_response is not None:
            return pending_response
        if state.sleeping and parsed.intent not in {
            IntentType.WAKE,
            IntentType.ALARM_STOP,
            IntentType.ALARM_CANCEL,
        }:
            return CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=parsed.intent,
                target=parsed.target,
                query=parsed.query,
                assistant_reply="I am sleeping. Say Danny to wake me.",
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=False,
                action_detail="sleep:locked",
            )
        pending_email_response = _resolve_pending_email(parsed)
        if pending_email_response is not None:
            if parsed.normalized_text:
                _append_turn("user", parsed.normalized_text)
            if pending_email_response.assistant_reply:
                _append_turn("assistant", pending_email_response.assistant_reply)
            return pending_email_response

        reply = "I did not understand that command."
        action_executed = False
        action_success: bool | None = None
        action_detail: str | None = None
        auto_captured: list[str] = []
        llm_routed_intent: IntentType | None = None
        heuristic_routed_intent: IntentType | None = None

        def clear_pending_media() -> None:
            state.pending_media_provider = None
            state.pending_media_query = None
            state.pending_media_options = None

        if (
            state.pending_write_request
            and parsed.intent == IntentType.UNKNOWN
            and parsed.normalized_text
        ):
            if _is_no(parsed.normalized_text):
                state.pending_write_request = None
                reply = "Okay, cancelled writing."
                action_success = True
                action_detail = "write:cancelled"
            else:
                combined_request = (
                    f"{state.pending_write_request}. "
                    f"Details: {parsed.normalized_text}"
                )
                state.pending_write_request = None
                reply, action_success, action_detail = _queue_write_job(combined_request)
            response = CommandResponse(
                raw_text=parsed.raw_text,
                normalized_text=parsed.normalized_text,
                intent=IntentType.WRITE_REQUEST,
                target=None,
                query=parsed.query,
                assistant_reply=reply,
                gesture_enabled=state.gesture_enabled,
                action_executed=False,
                action_success=action_success,
                action_detail=action_detail,
            )
            _append_turn("user", parsed.normalized_text)
            _append_turn("assistant", reply)
            return response

        if parsed.intent == IntentType.UNKNOWN and parsed.normalized_text:
            heuristic_routed = _try_heuristic_route_command(parsed)
            if heuristic_routed is not None:
                parsed = heuristic_routed
                heuristic_routed_intent = parsed.intent

        if parsed.intent == IntentType.UNKNOWN and parsed.normalized_text:
            llm_routed = _try_llm_route_command(parsed, voice_mode=voice_mode)
            if llm_routed is not None:
                parsed = llm_routed
                llm_routed_intent = parsed.intent

        if parsed.intent == IntentType.GESTURE_ON:
            state.gesture_enabled = True
            gesture_service.enable()
            reply = "Gesture control is now on."
        elif parsed.intent == IntentType.GESTURE_OFF:
            state.gesture_enabled = False
            gesture_service.disable()
            reply = "Gesture control is now off."
        elif parsed.intent == IntentType.TIME_QUERY:
            local_now = datetime.now().astimezone()
            reply = f"It is {local_now.strftime('%I:%M %p')} {local_now.strftime('%Z')}."
            action_success = True
            action_detail = "time:local"
        elif parsed.intent == IntentType.WEATHER_QUERY:
            weather_result = weather_service.handle_query(
                parsed.query or parsed.normalized_text
            )
            reply = weather_result.message
            action_success = weather_result.ok
            action_detail = f"weather:{weather_result.source}"
            if weather_result.from_cache:
                action_detail = f"{action_detail}:cache"
            if weather_result.error_category:
                action_detail = f"{action_detail}; error={weather_result.error_category}"
        elif parsed.intent == IntentType.EMOTION_CHECK:
            emotion_result, _ = _run_emotion_check()
            reply = _format_emotion_reply(
                parsed.query or parsed.normalized_text,
                emotion_result,
            )
            action_success = emotion_result.ok
            if emotion_result.ok:
                action_detail = "emotion:ok"
            else:
                action_detail = (
                    f"emotion:error:{emotion_result.error_code or 'unknown'}"
                )
        elif parsed.intent == IntentType.ALARM_SET:
            reply, action_success, action_detail, alarm_id = _set_alarm_from_request(
                parsed.query or parsed.normalized_text
            )
            if alarm_id:
                action_detail = f"{action_detail}; id={alarm_id}"
        elif parsed.intent == IntentType.ALARM_CANCEL:
            if alarm_service.active_alarm_id is not None:
                stopped, note = alarm_service.stop_active_alarm()
                reply = note
                action_success = stopped
                action_detail = "alarm:stop" if stopped else "alarm:not_ringing"
            else:
                cancelled, note = alarm_service.cancel_next_alarm()
                reply = note
                action_success = cancelled
                action_detail = "alarm:cancel_next" if cancelled else "alarm:none_upcoming"
        elif parsed.intent == IntentType.ALARM_STOP:
            stopped, note = alarm_service.stop_active_alarm()
            reply = note
            action_success = stopped
            action_detail = "alarm:stop" if stopped else "alarm:not_ringing"
        elif parsed.intent == IntentType.REMINDER_SET:
            reply, action_success, action_detail = _set_reminder_from_request(
                parsed.query or parsed.normalized_text
            )
        elif parsed.intent == IntentType.REMINDER_LIST:
            reminders = reminder_service.list_reminders(include_done=False)
            if not reminders:
                reply = "You have no upcoming reminders."
                action_success = True
                action_detail = "reminder:list_empty"
            else:
                lines = ["Upcoming reminders:"]
                for index, item in enumerate(reminders[:12], start=1):
                    lines.append(
                        f"{index}. {_format_reminder_local(item.remind_at_utc)} - {item.message}"
                    )
                if len(reminders) > 12:
                    lines.append(f"And {len(reminders) - 12} more reminders.")
                reply = "\n".join(lines)
                action_success = True
                action_detail = "reminder:list"
        elif parsed.intent == IntentType.REMINDER_CANCEL:
            selector = (parsed.query or "").strip()
            if selector in {"", "next"}:
                ok, note, _ = reminder_service.cancel_next()
                reply = note
                action_success = ok
                action_detail = "reminder:cancel_next"
            else:
                ok, note, _ = reminder_service.cancel_reminder(selector)
                reply = note
                action_success = ok
                action_detail = "reminder:cancel"
        elif parsed.intent == IntentType.REPLY_STYLE_SET:
            style = (parsed.query or "").strip().lower()
            try:
                prefs = preferences_service.set_reply_style(style)
            except ValueError as exc:
                reply = str(exc)
                action_success = False
                action_detail = "prefs:reply_style_invalid"
            else:
                reply = f"Reply style set to {prefs.reply_style}."
                action_success = True
                action_detail = "prefs:reply_style"
        elif parsed.intent == IntentType.CORRECTION_ADD:
            payload = parsed.query or ""
            wrong, sep, right = payload.partition("|||")
            if not sep or not wrong.strip() or not right.strip():
                reply = "Use: correct <wrong phrase> to <right phrase>."
                action_success = False
                action_detail = "prefs:correction_invalid"
            else:
                preferences_service.add_correction(wrong.strip(), right.strip())
                reply = f"Correction saved: {wrong.strip()} -> {right.strip()}."
                action_success = True
                action_detail = "prefs:correction_add"
        elif parsed.intent == IntentType.CORRECTION_REMOVE:
            removed = preferences_service.remove_correction(parsed.query or "")
            if removed:
                reply = "Correction removed."
                action_success = True
                action_detail = "prefs:correction_remove"
            else:
                reply = "That correction was not found."
                action_success = False
                action_detail = "prefs:correction_missing"
        elif parsed.intent == IntentType.CORRECTION_LIST:
            corrections = preferences_service.get().input_corrections or {}
            if not corrections:
                reply = "No corrections saved."
                action_success = True
                action_detail = "prefs:correction_list_empty"
            else:
                lines = ["Correction profile:"]
                for wrong, right in sorted(corrections.items(), key=lambda item: item[0])[:20]:
                    lines.append(f"{wrong} -> {right}")
                reply = "\n".join(lines)
                action_success = True
                action_detail = "prefs:correction_list"
        elif parsed.intent == IntentType.TODO_ADD:
            try:
                item = todo_service.add_task(parsed.query or "")
            except ValueError as exc:
                reply = str(exc)
                action_success = False
                action_detail = "todo:add_invalid"
            else:
                reply = f"Added task: {item.text}"
                action_success = True
                action_detail = f"todo:add; id={item.task_id}"
        elif parsed.intent == IntentType.TODO_LIST:
            reply = _format_todo_list_reply()
            action_success = True
            action_detail = "todo:list"
        elif parsed.intent == IntentType.TODO_DONE:
            ok, note, item = todo_service.complete_task(parsed.query or "")
            reply = note if not item else f"{note} {item.text}"
            action_success = ok
            action_detail = "todo:done"
        elif parsed.intent == IntentType.TODO_REMOVE:
            ok, note = todo_service.remove_task(parsed.query or "")
            reply = note
            action_success = ok
            action_detail = "todo:remove"
        elif parsed.intent == IntentType.TODO_CLEAR:
            mode = (parsed.query or "completed").strip().lower()
            if mode == "all":
                removed = todo_service.clear_all()
                reply = f"Cleared {removed} task(s)."
                action_success = True
                action_detail = "todo:clear_all"
            else:
                removed = todo_service.clear_completed()
                reply = f"Cleared {removed} completed task(s)."
                action_success = True
                action_detail = "todo:clear_completed"
        elif parsed.intent == IntentType.EMAIL_SEND:
            to_email, subject, body = _parse_email_payload(parsed.query or parsed.normalized_text)
            if to_email and subject and body:
                state.pending_email_draft = PendingEmailDraft(
                    to_label=None,
                    to_email=to_email,
                    subject=subject,
                    body=body,
                )
                reply = (
                    f"Ready to send email to {to_email}. "
                    f"Subject: {subject}. Say yes to send or no to cancel."
                )
                action_success = True
                action_detail = "email:await_confirm"
            else:
                target_selector = _extract_email_target(parsed.query or parsed.normalized_text)
                if not target_selector:
                    reply = (
                        "Say: email <contact name>. Then I will ask subject and body before sending."
                    )
                    action_success = False
                    action_detail = "email:invalid_format"
                else:
                    reply, action_success, action_detail = _start_email_draft(target_selector)
        elif parsed.intent == IntentType.SKILL_GENERATE:
            name, description = _parse_skill_generate_payload(parsed.query or "")
            if not name or not description:
                reply = (
                    "Use: create skill <name> that <behavior>."
                )
                action_success = False
                action_detail = "skill:generate_invalid"
            else:
                state.pending_skill_generation = True
                try:
                    generation = skill_generator.generate(name=name, description=description)
                except ValueError as exc:
                    reply = str(exc)
                    action_success = False
                    action_detail = "skill:generate_failed"
                    state.last_skill_verifier_status = str(exc)
                else:
                    state.last_skill_verifier_status = generation.verification.report
                    if generation.verification.ok:
                        install_key = generation.item.skill_id
                        reply = (
                            f"{generation.preview} Verification passed. "
                            f"Say install skill {install_key} to proceed."
                        )
                        action_success = True
                        action_detail = "skill:generate_verified"
                    else:
                        reply = (
                            f"{generation.preview} {generation.verification.report} "
                            "Fix the request and generate again."
                        )
                        action_success = False
                        action_detail = "skill:generate_unverified"
                finally:
                    state.pending_skill_generation = False
        elif parsed.intent == IntentType.SKILL_INSTALL:
            identifier = " ".join((parsed.query or "").split()).strip()
            if not identifier:
                reply = "Say: install skill <name>."
                action_success = False
                action_detail = "skill:install_missing"
            else:
                pending_skill = skill_registry.get_pending(identifier)
                if pending_skill is None:
                    installed_skill = skill_store.get_installed(identifier)
                    if installed_skill is not None:
                        reply = f"Skill {installed_skill.name} is already installed."
                        action_success = True
                        action_detail = "skill:already_installed"
                    else:
                        reply = f"Pending skill '{identifier}' not found."
                        action_success = False
                        action_detail = "skill:pending_not_found"
                elif not pending_skill.verified:
                    reply = (
                        f"Cannot install {pending_skill.name}. "
                        f"{pending_skill.verifier_report or 'Verification failed.'}"
                    )
                    action_success = False
                    action_detail = "skill:install_blocked"
                else:
                    state.pending_skill_install = PendingSkillInstall(
                        skill_id=pending_skill.skill_id,
                        skill_name=pending_skill.name,
                    )
                    reply = (
                        f"Ready to install skill {pending_skill.name}. "
                        "Say yes to confirm or no to cancel."
                    )
                    action_success = True
                    action_detail = "skill:await_confirm"
        elif parsed.intent == IntentType.SKILL_LIST:
            reply = _format_skill_list_reply()
            action_success = True
            action_detail = "skill:list"
        elif parsed.intent == IntentType.SKILL_REMOVE:
            identifier = " ".join((parsed.query or "").split()).strip()
            if not identifier:
                reply = "Say: remove skill <name>."
                action_success = False
                action_detail = "skill:remove_missing"
            else:
                removed = skill_registry.remove_installed(identifier)
                if removed is None:
                    reply = f"Installed skill '{identifier}' not found."
                    action_success = False
                    action_detail = "skill:remove_not_found"
                else:
                    loaded_count, reload_errors = skill_registry.reload()
                    if reload_errors:
                        state.last_skill_verifier_status = "; ".join(reload_errors[:2])
                    else:
                        state.last_skill_verifier_status = f"Loaded {loaded_count} skill(s)."
                    reply = f"Removed skill {removed.name}."
                    action_success = True
                    action_detail = "skill:removed"
        elif parsed.intent == IntentType.SKILL_RELOAD:
            loaded_count, reload_errors = skill_registry.reload()
            if reload_errors:
                state.last_skill_verifier_status = "; ".join(reload_errors[:2])
                reply = (
                    f"Reloaded with {len(reload_errors)} error(s). "
                    + "; ".join(reload_errors[:2])
                )
                action_success = False
                action_detail = "skill:reload_errors"
            else:
                state.last_skill_verifier_status = f"Loaded {loaded_count} skill(s)."
                reply = f"Reloaded skills. Active skills: {loaded_count}."
                action_success = True
                action_detail = "skill:reloaded"
        elif parsed.intent == IntentType.SCREEN_HELP:
            context = action_executor.screen_context()
            window_title = context.get("window_title", "").strip() or "unknown window"
            clipboard = context.get("clipboard_text", "").strip()
            if not clipboard:
                reply = (
                    f"I can see the active window is '{window_title}', but clipboard text is empty. "
                    "Select content and press copy, then ask again."
                )
                action_success = True
                action_detail = "screen:context_no_clipboard"
            elif not llm_adapter.enabled:
                reply = (
                    f"Active window: {window_title}. "
                    f"Clipboard preview: {' '.join(clipboard.split())[:280]}"
                )
                action_success = True
                action_detail = "screen:context_only"
            elif not llm_lock.acquire(timeout=0.8):
                reply = "I captured your screen context, but the model is busy. Please try again."
                action_success = False
                action_detail = "screen:llm_busy"
            else:
                prompt = (
                    "You are Danny helping the user with what is currently on screen.\n"
                    "Give practical next steps only.\n"
                    "Do not mention CORS, OPTIONS requests, or backend dev debugging unless user asked.\n"
                    "Do not use markdown code fences.\n"
                    f"Active window title: {window_title}\n"
                    "Clipboard text from user's current screen selection:\n"
                    f"{clipboard[:4000]}\n\n"
                    f"User request: {parsed.normalized_text or 'help with this screen'}"
                )
                try:
                    llm_result = llm_adapter.generate(prompt)
                finally:
                    llm_lock.release()
                reply = llm_result.text if llm_result.success else "I could not analyze this screen right now."
                action_success = llm_result.success
                action_detail = "screen:llm"
        elif parsed.intent == IntentType.SLEEP:
            state.sleeping = True
            state.pending_write_request = None
            state.pending_confirmation = None
            state.pending_email_draft = None
            state.pending_skill_install = None
            state.pending_skill_generation = False
            clear_pending_media()
            state.conversation_active_until = None
            state.write_stop_requested = True
            state.write_cancel_requested = True
            tts_service.stop_speaking(reason="sleep")
            reply = "Going to sleep. Say Danny to wake me."
            action_success = True
            action_detail = "sleep:on"
        elif parsed.intent == IntentType.WAKE:
            state.sleeping = False
            _activate_conversation()
            reply = "I am awake."
            action_success = True
            action_detail = "sleep:off"
        elif parsed.intent == IntentType.STOP_WRITING:
            if alarm_service.active_alarm_id is not None:
                stopped_alarm, note_alarm = alarm_service.stop_active_alarm()
                if stopped_alarm:
                    reply = note_alarm
                    action_success = True
                    action_detail = "alarm:stop"
                    response = CommandResponse(
                        raw_text=parsed.raw_text,
                        normalized_text=parsed.normalized_text,
                        intent=IntentType.ALARM_STOP,
                        target=None,
                        query=parsed.query,
                        assistant_reply=reply,
                        gesture_enabled=state.gesture_enabled,
                        action_executed=False,
                        action_success=action_success,
                        action_detail=action_detail,
                    )
                    if parsed.normalized_text:
                        _append_turn("user", parsed.normalized_text)
                    _append_turn("assistant", reply)
                    return response
            stopped_any = (
                state.writing_in_progress
                or state.writing_generation_in_progress
                or bool(state.pending_write_request)
            )
            state.write_stop_requested = True
            state.write_cancel_requested = True
            state.pending_write_request = None
            stop_result = tts_service.stop_speaking(reason="stop")
            if stop_result.stopped:
                stopped_any = True
            reply = "Stopped." if stopped_any else "Nothing is running to stop."
            action_success = stopped_any
            action_detail = "stop:ok" if stopped_any else "stop:nothing"
        elif parsed.intent == IntentType.CONTINUE:
            resumed = tts_service.resume()
            reply = resumed.message
            action_executed = resumed.started
            action_success = resumed.started
            action_detail = "tts:resume" if resumed.started else "tts:resume_empty"
        elif parsed.intent == IntentType.WRITE_REQUEST:
            request_text = (parsed.query or "").strip()
            if not request_text:
                reply = "What should I write?"
                action_success = False
                action_detail = "write:missing"
            elif _is_profile_write_request(request_text) and memory_service.fact_count() == 0:
                reply = (
                    "I do not have your personal profile facts yet. "
                    "Import your details in Settings -> Personal Memory first."
                )
                action_success = False
                action_detail = "write:missing_profile"
            else:
                if _is_generic_write_request(request_text):
                    state.pending_write_request = request_text
                    reply = (
                        "Sure. What should I write exactly? "
                        "Tell me topic, tone, length, and where you want to send it."
                    )
                    action_success = True
                    action_detail = "write:awaiting_details"
                elif "essay" in request_text.lower():
                    has_topic = any(token in request_text.lower() for token in ("about ", "on "))
                    has_limit = any(token in request_text.lower() for token in (" word", " words", "under ", "within "))
                    if not has_topic or not has_limit:
                        state.pending_write_request = request_text
                        reply = "Tell me the topic and word limit, for example quantum mechanics under 50 words."
                        action_success = True
                        action_detail = "write:awaiting_details"
                    else:
                        state.pending_write_request = None
                        reply, action_success, action_detail = _queue_write_job(request_text)
                else:
                    state.pending_write_request = None
                    reply, action_success, action_detail = _queue_write_job(request_text)
        elif parsed.intent in {
            IntentType.OPEN,
            IntentType.OPEN_INBOX,
            IntentType.SEARCH_WEB,
            IntentType.SEARCH_YOUTUBE,
            IntentType.PLAY_YOUTUBE,
            IntentType.PLAY_SPOTIFY,
            IntentType.PAUSE_MEDIA,
            IntentType.SCROLL_UP,
            IntentType.SCROLL_DOWN,
            IntentType.CLICK_TARGET,
            IntentType.VOLUME_UP,
            IntentType.VOLUME_DOWN,
            IntentType.VOLUME_SET,
            IntentType.VOLUME_MUTE,
            IntentType.VOLUME_UNMUTE,
            IntentType.TYPE_TEXT,
            IntentType.SEND,
            IntentType.CLEAR_EVERYTHING,
            IntentType.BACKSPACE,
            IntentType.UNDO,
            IntentType.DELETE_WORD,
            IntentType.WINDOW_MANAGE,
        }:
            if action_confirmation_enabled and parsed.intent in {
                IntentType.OPEN,
                IntentType.TYPE_TEXT,
                IntentType.DELETE_WORD,
            }:
                state.pending_confirmation = PendingConfirmation(
                    intent=parsed.intent,
                    raw_text=parsed.raw_text,
                    normalized_text=parsed.normalized_text,
                    target=parsed.target,
                    query=parsed.query,
                    prompt="Please say yes to confirm or no to cancel.",
                )
                reply = state.pending_confirmation.prompt
                action_success = True
                action_detail = "confirm:pending"
            else:
                result = action_executor.execute(parsed)
                reply = result.message
                action_executed = result.executed
                action_success = result.success
                action_detail = result.message
                if (
                    parsed.intent == IntentType.OPEN
                    and not result.success
                    and isinstance(result.message, str)
                    and result.message.lower().startswith("unsupported open target")
                ):
                    phrase = parsed.target or parsed.query or parsed.normalized_text or parsed.raw_text
                    suggestions = action_executor.suggest_open_candidates(phrase, limit=3)
                    if suggestions:
                        if len(suggestions) == 1:
                            reply = (
                                f"I could not map that target exactly. "
                                f"Did you mean {suggestions[0]}? Say 'open {suggestions[0]}'."
                            )
                        else:
                            suggestion_text = ", ".join(suggestions)
                            reply = (
                                "I could not map that target exactly. "
                                f"Try one of these: {suggestion_text}."
                            )
                        action_success = False
                        action_executed = False
                        action_detail = f"open:suggestions:{'|'.join(suggestions)}"
                if parsed.intent == IntentType.OPEN and result.success:
                    memory_service.remember_open_target(parsed.target)
        elif parsed.intent == IntentType.MEMORY_SAVE:
            saved = memory_service.capture_explicit(parsed.raw_text)
            reply = memory_service.saved_reply(saved)
            action_success = bool(saved)
            action_detail = "memory:save"
        elif parsed.intent == IntentType.MEMORY_RECALL:
            reply = memory_service.recall(parsed.query)
            action_success = True
            action_detail = "memory:recall"
        elif parsed.intent == IntentType.MEMORY_FORGET:
            forgot, note = memory_service.forget(parsed.query)
            reply = note
            action_success = forgot
            action_detail = "memory:forget"
        elif parsed.intent == IntentType.UNKNOWN:
            skill_execution = None
            if parsed.normalized_text:
                skill_execution = skill_registry.run_matching_skill(
                    parsed.normalized_text,
                    context={
                        "voice_mode": voice_mode,
                        "now_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
            if skill_execution is not None:
                reply = _format_skill_output_reply(
                    skill_execution.output,
                    skill_execution.item.name,
                )
                action_success = True
                action_detail = f"skill:run:{skill_execution.item.slug}"
            else:
                captured = memory_service.auto_capture(parsed.raw_text)
                auto_captured = [f"{item.field}:{item.value}" for item in captured]
                if captured and memory_service.looks_like_personal_fact_statement(parsed.raw_text):
                    reply = memory_service.saved_reply(captured)
                    action_success = True
                    action_detail = "memory:auto_capture"
                elif _is_eusha_profile_question(parsed.normalized_text):
                    reply = _eusha_profile_reply()
                    action_success = True
                    action_detail = "assistant:eusha_profile"
                elif _is_creator_question(parsed.normalized_text):
                    reply = _creator_short_reply()
                    action_success = True
                    action_detail = "assistant:creator"
                elif _is_capability_question(parsed.normalized_text):
                    reply = _capability_reply()
                    action_success = True
                    action_detail = "assistant:capabilities"
                elif _is_black_hole_question(parsed.normalized_text):
                    reply = _black_hole_reply()
                    action_success = True
                    action_detail = "assistant:black_hole"
                elif _looks_like_action_request(parsed.normalized_text):
                    suggestions = action_executor.suggest_open_candidates(parsed.normalized_text, limit=3)
                    if suggestions:
                        suggestion_text = ", ".join(suggestions)
                        reply = (
                            "I understood this as a command, but target is unclear. "
                            f"Try: open {suggestions[0]}. Other options: {suggestion_text}."
                        )
                        action_success = False
                        action_detail = "command:clarify_open"
                    else:
                        reply = (
                            "I understood this as a command. "
                            "Please rephrase with action + target, for example: open facebook."
                        )
                        action_success = False
                        action_detail = "command:clarify_generic"
                elif parsed.normalized_text:
                    llm_prompt = _build_llm_prompt(parsed.normalized_text, voice_mode=voice_mode)
                    wait_seconds = 0.55 if voice_mode else 0.0
                    if not llm_lock.acquire(timeout=wait_seconds):
                        reply = "LLM is busy with another request. Please try again."
                        action_success = False
                        action_detail = "llm:busy"
                    else:
                        llm_options: dict[str, object] | None = None
                        if voice_mode:
                            llm_options = {
                                "num_predict": max(48, min(int(config.llm_num_predict), 72)),
                                "num_ctx": min(int(config.llm_num_ctx), 512),
                                "temperature": min(float(config.llm_temperature), 0.2),
                            }
                        try:
                            llm_result = llm_adapter.generate(llm_prompt, options_override=llm_options)
                        finally:
                            llm_lock.release()
                        reply = llm_result.text
                        action_success = llm_result.success
                        action_detail = f"{llm_result.runtime}:{llm_result.model}"
                        if llm_result.success:
                            state.llm_loaded = True
                else:
                    reply = "Please say a command after the wake word."

        if llm_routed_intent is not None:
            routed_prefix = f"llm_route:{llm_routed_intent.value}"
            if action_detail:
                action_detail = f"{routed_prefix}; {action_detail}"
            else:
                action_detail = routed_prefix
        if heuristic_routed_intent is not None:
            routed_prefix = f"heuristic_route:{heuristic_routed_intent.value}"
            if action_detail:
                action_detail = f"{routed_prefix}; {action_detail}"
            else:
                action_detail = routed_prefix

        if auto_captured and action_detail:
            action_detail = f"{action_detail}; auto_memory={','.join(auto_captured[:3])}"

        response = CommandResponse(
            raw_text=parsed.raw_text,
            normalized_text=parsed.normalized_text,
            intent=parsed.intent,
            target=parsed.target,
            query=parsed.query,
            assistant_reply=reply,
            gesture_enabled=state.gesture_enabled,
            action_executed=action_executed,
            action_success=action_success,
            action_detail=action_detail,
        )
        if parsed.normalized_text:
            _append_turn("user", parsed.normalized_text)
        if reply:
            _append_turn("assistant", reply)
        return response

    @app.post("/command", response_model=CommandResponse)
    def command(payload: CommandRequest) -> CommandResponse:
        return execute_command_text(payload.text)

    @app.post("/voice/process", response_model=VoiceProcessResponse)
    def process_voice(payload: VoiceProcessRequest) -> VoiceProcessResponse:
        tts_interrupted = False
        tts_interrupt_reason: str | None = None
        tts_interrupt_speech_id: str | None = None

        if not state.speech_enabled:
            return VoiceProcessResponse(
                wake_detected=False,
                transcribed_text="",
                command=None,
                note="Speech processing is disabled.",
                tts_interrupted=tts_interrupted,
                tts_interrupt_reason=tts_interrupt_reason,
                tts_interrupt_speech_id=tts_interrupt_speech_id,
            )

        transcript = stt_service.transcribe_utterance(payload.utterance)
        transcribed_text = " ".join((transcript.text or "").split()).strip()
        raw_parsed_voice = intent_router.parse(transcribed_text)
        if raw_parsed_voice.intent in {
            IntentType.CORRECTION_ADD,
            IntentType.CORRECTION_REMOVE,
            IntentType.CORRECTION_LIST,
        }:
            corrected_transcribed_text = transcribed_text
        else:
            corrected_transcribed_text = preferences_service.apply_input_corrections(
                transcribed_text
            )
        now = datetime.now(timezone.utc)
        if not transcribed_text:
            return VoiceProcessResponse(
                wake_detected=False,
                transcribed_text="",
                command=None,
                note="No speech detected.",
                tts_interrupted=tts_interrupted,
                tts_interrupt_reason=tts_interrupt_reason,
                tts_interrupt_speech_id=tts_interrupt_speech_id,
            )

        parsed_voice = intent_router.parse(corrected_transcribed_text)
        if alarm_service.active_alarm_id is not None and (
            parsed_voice.intent
            in {IntentType.ALARM_STOP, IntentType.ALARM_CANCEL, IntentType.STOP_WRITING}
            or _looks_like_alarm_control_phrase(corrected_transcribed_text)
        ):
            direct_text = corrected_transcribed_text
            if parsed_voice.intent in {IntentType.STOP_WRITING, IntentType.UNKNOWN}:
                direct_text = "stop alarm"
            command_response = execute_command_text(direct_text, voice_mode=True)
            return VoiceProcessResponse(
                wake_detected=False,
                transcribed_text=transcribed_text,
                command=command_response,
                note="Alarm control command processed.",
                tts_interrupted=tts_interrupted,
                tts_interrupt_reason=tts_interrupt_reason,
                tts_interrupt_speech_id=tts_interrupt_speech_id,
            )

        normalized_voice = re.sub(r"\s+", " ", corrected_transcribed_text.lower()).strip()
        if (
            normalized_voice
            and state.last_voice_text == normalized_voice
            and state.last_voice_at
            and (now - state.last_voice_at).total_seconds() < 1.6
        ):
            return VoiceProcessResponse(
                wake_detected=False,
                transcribed_text=transcribed_text,
                command=None,
                note="Duplicate voice input ignored.",
                tts_interrupted=tts_interrupted,
                tts_interrupt_reason=tts_interrupt_reason,
                tts_interrupt_speech_id=tts_interrupt_speech_id,
            )
        state.last_voice_text = normalized_voice
        state.last_voice_at = now

        wake = wake_service.detect(payload.utterance, corrected_transcribed_text)
        interrupt_command = _is_direct_interrupt_command(corrected_transcribed_text)

        # Global echo suppression: if the mic heard Danny's own recent TTS,
        # ignore it unless wake word is explicitly present.
        if (
            _is_probable_tts_echo(corrected_transcribed_text, now)
            and not wake.detected
            and not interrupt_command
        ):
            return VoiceProcessResponse(
                wake_detected=False,
                transcribed_text=transcribed_text,
                command=None,
                note="No speech detected.",
                tts_interrupted=False,
                tts_interrupt_reason=None,
                tts_interrupt_speech_id=None,
            )

        # Barge-in policy:
        # while TTS is playing, interrupt only when wake word is detected.
        if config.barge_in_enabled and tts_service.playing:
            if not wake.detected and not interrupt_command:
                return VoiceProcessResponse(
                    wake_detected=False,
                    transcribed_text=transcribed_text,
                    command=None,
                    note="Say Danny to interrupt.",
                    tts_interrupted=False,
                    tts_interrupt_reason=None,
                    tts_interrupt_speech_id=None,
                )
            stop_result = tts_service.stop_speaking(reason="barge_in")
            tts_interrupted = stop_result.stopped
            tts_interrupt_reason = stop_result.reason
            tts_interrupt_speech_id = stop_result.speech_id
            if interrupt_command and not wake.detected:
                command_response = execute_command_text(
                    corrected_transcribed_text,
                    voice_mode=True,
                )
                return VoiceProcessResponse(
                    wake_detected=False,
                    transcribed_text=transcribed_text,
                    command=command_response,
                    note="Interrupt command processed.",
                    tts_interrupted=tts_interrupted,
                    tts_interrupt_reason=tts_interrupt_reason,
                    tts_interrupt_speech_id=tts_interrupt_speech_id,
                )

        if state.sleeping:
            if not wake.detected:
                return VoiceProcessResponse(
                    wake_detected=False,
                    transcribed_text=transcribed_text,
                    command=None,
                    note="Assistant is sleeping. Say Danny to wake me.",
                    tts_interrupted=tts_interrupted,
                    tts_interrupt_reason=tts_interrupt_reason,
                    tts_interrupt_speech_id=tts_interrupt_speech_id,
                )
            state.sleeping = False
            _activate_conversation(now)
            if not wake.remaining_text:
                preferred_name = memory_service.preferred_name() or "there"
                return VoiceProcessResponse(
                    wake_detected=True,
                    wake_phrase=wake.wake_phrase,
                    transcribed_text=transcribed_text,
                    command=None,
                    note=f"I am awake. How can I help you {preferred_name}?",
                    tts_interrupted=tts_interrupted,
                    tts_interrupt_reason=tts_interrupt_reason,
                    tts_interrupt_speech_id=tts_interrupt_speech_id,
                )
            command_response = execute_command_text(wake.remaining_text, voice_mode=True)
            if command_response.intent != IntentType.SLEEP:
                _activate_conversation(now)
            return VoiceProcessResponse(
                wake_detected=True,
                wake_phrase=wake.wake_phrase,
                transcribed_text=transcribed_text,
                command=command_response,
                note="Wake word detected and command processed.",
                tts_interrupted=tts_interrupted,
                tts_interrupt_reason=tts_interrupt_reason,
                tts_interrupt_speech_id=tts_interrupt_speech_id,
            )

        if wake.detected:
            _activate_conversation(now)
            if not wake.remaining_text:
                preferred_name = memory_service.preferred_name() or "there"
                return VoiceProcessResponse(
                    wake_detected=True,
                    wake_phrase=wake.wake_phrase,
                    transcribed_text=transcribed_text,
                    command=None,
                    note=f"How can I help you {preferred_name}?",
                    tts_interrupted=tts_interrupted,
                    tts_interrupt_reason=tts_interrupt_reason,
                    tts_interrupt_speech_id=tts_interrupt_speech_id,
                )
            command_response = execute_command_text(wake.remaining_text, voice_mode=True)
            if command_response.intent != IntentType.SLEEP:
                _activate_conversation(now)
            return VoiceProcessResponse(
                wake_detected=True,
                wake_phrase=wake.wake_phrase,
                transcribed_text=transcribed_text,
                command=command_response,
                note="Wake word detected and command processed.",
                tts_interrupted=tts_interrupted,
                tts_interrupt_reason=tts_interrupt_reason,
                tts_interrupt_speech_id=tts_interrupt_speech_id,
            )

        if _conversation_seconds_remaining(now) > 0:
            command_response = execute_command_text(
                corrected_transcribed_text,
                voice_mode=True,
            )
            if command_response.intent != IntentType.SLEEP:
                _activate_conversation(now)
            return VoiceProcessResponse(
                wake_detected=False,
                transcribed_text=transcribed_text,
                command=command_response,
                note="Session command processed without wake word.",
                tts_interrupted=tts_interrupted,
                tts_interrupt_reason=tts_interrupt_reason,
                tts_interrupt_speech_id=tts_interrupt_speech_id,
            )

        return VoiceProcessResponse(
            wake_detected=False,
            transcribed_text=transcribed_text,
            command=None,
            note="Wake word not detected.",
            tts_interrupted=tts_interrupted,
            tts_interrupt_reason=tts_interrupt_reason,
            tts_interrupt_speech_id=tts_interrupt_speech_id,
        )

    @app.get("/settings/memory", response_model=MemorySnapshotResponse)
    def get_memory_snapshot() -> MemorySnapshotResponse:
        rows = [
            MemoryFactValues(field=field, values=values)
            for field, values in memory_service.snapshot()
        ]
        return MemorySnapshotResponse(
            fact_count=memory_service.fact_count(),
            facts=rows,
        )

    @app.post("/settings/memory/import", response_model=MemoryImportResponse)
    def import_memory(payload: MemoryImportRequest) -> MemoryImportResponse:
        saved = memory_service.import_paragraph(payload.text)
        grouped: dict[str, list[str]] = {}
        for item in saved:
            grouped.setdefault(item.field, []).append(item.value)
        rows = [
            MemoryFactValues(field=field, values=values)
            for field, values in sorted(grouped.items(), key=lambda x: x[0])
        ]
        return MemoryImportResponse(
            saved_count=len(saved),
            message=memory_service.saved_reply(saved),
            saved=rows,
        )

    @app.get("/todos", response_model=TodoListResponse)
    def list_todos(include_done: bool = True) -> TodoListResponse:
        tasks = todo_service.list_tasks(include_done=include_done)
        return TodoListResponse(tasks=[_todo_to_model(item) for item in tasks])

    @app.post("/todos", response_model=TodoActionResponse)
    def add_todo(payload: TodoCreateRequest) -> TodoActionResponse:
        try:
            item = todo_service.add_task(payload.text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return TodoActionResponse(
            ok=True,
            message="Task added.",
            item=_todo_to_model(item),
        )

    @app.post("/todos/complete", response_model=TodoActionResponse)
    def complete_todo(payload: TodoActionRequest) -> TodoActionResponse:
        ok, message, item = todo_service.complete_task(payload.selector)
        return TodoActionResponse(
            ok=ok,
            message=message,
            item=_todo_to_model(item) if item else None,
        )

    @app.post("/todos/reopen", response_model=TodoActionResponse)
    def reopen_todo(payload: TodoActionRequest) -> TodoActionResponse:
        ok, message, item = todo_service.reopen_task(payload.selector)
        return TodoActionResponse(
            ok=ok,
            message=message,
            item=_todo_to_model(item) if item else None,
        )

    @app.post("/todos/remove", response_model=TodoActionResponse)
    def remove_todo(payload: TodoActionRequest) -> TodoActionResponse:
        ok, message = todo_service.remove_task(payload.selector)
        return TodoActionResponse(ok=ok, message=message)

    @app.post("/todos/clear-completed", response_model=TodoActionResponse)
    def clear_completed_todos() -> TodoActionResponse:
        removed = todo_service.clear_completed()
        return TodoActionResponse(
            ok=True,
            message=f"Cleared {removed} completed task(s).",
            affected=removed,
        )

    @app.post("/todos/clear-all", response_model=TodoActionResponse)
    def clear_all_todos() -> TodoActionResponse:
        removed = todo_service.clear_all()
        return TodoActionResponse(
            ok=True,
            message=f"Cleared {removed} task(s).",
            affected=removed,
        )

    @app.get("/reminders", response_model=ReminderListResponse)
    def list_reminders(include_done: bool = False) -> ReminderListResponse:
        items = reminder_service.list_reminders(include_done=include_done)
        return ReminderListResponse(reminders=[_reminder_to_model(item) for item in items])

    @app.post("/reminders", response_model=ReminderActionResponse)
    def create_reminder(payload: ReminderCreateRequest) -> ReminderActionResponse:
        when_utc, error = _parse_reminder_time(payload.when)
        if when_utc is None:
            raise HTTPException(status_code=400, detail=error or "Invalid reminder time.")
        message = " ".join((payload.message or "").split()).strip()
        if not message:
            raise HTTPException(status_code=400, detail="message is required")
        item = reminder_service.add_reminder(message=message, remind_at_utc=when_utc)
        return ReminderActionResponse(
            ok=True,
            message=f"Reminder set for {_format_reminder_local(item.remind_at_utc)}.",
            item=_reminder_to_model(item),
        )

    @app.post("/reminders/cancel-next", response_model=ReminderActionResponse)
    def cancel_next_reminder() -> ReminderActionResponse:
        ok, message, item = reminder_service.cancel_next()
        return ReminderActionResponse(
            ok=ok,
            message=message,
            item=_reminder_to_model(item) if item else None,
        )

    @app.delete("/reminders/{reminder_id}", response_model=ReminderActionResponse)
    def cancel_reminder(reminder_id: str) -> ReminderActionResponse:
        ok, message, item = reminder_service.cancel_reminder(reminder_id)
        return ReminderActionResponse(
            ok=ok,
            message=message,
            item=_reminder_to_model(item) if item else None,
        )

    @app.get("/preferences", response_model=PreferencesResponse)
    def get_preferences() -> PreferencesResponse:
        prefs = preferences_service.get()
        return PreferencesResponse(
            reply_style=prefs.reply_style,
            input_corrections=prefs.input_corrections or {},
        )

    @app.put("/preferences/reply-style", response_model=PreferencesResponse)
    def set_reply_style(payload: ReplyStyleRequest) -> PreferencesResponse:
        try:
            prefs = preferences_service.set_reply_style(payload.style)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return PreferencesResponse(
            reply_style=prefs.reply_style,
            input_corrections=prefs.input_corrections or {},
        )

    @app.post("/preferences/corrections", response_model=PreferencesResponse)
    def add_correction(payload: CorrectionRequest) -> PreferencesResponse:
        try:
            prefs = preferences_service.add_correction(payload.wrong, payload.right)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return PreferencesResponse(
            reply_style=prefs.reply_style,
            input_corrections=prefs.input_corrections or {},
        )

    @app.post("/preferences/corrections/remove", response_model=PreferencesResponse)
    def remove_correction(payload: CorrectionRemoveRequest) -> PreferencesResponse:
        preferences_service.remove_correction(payload.wrong)
        prefs = preferences_service.get()
        return PreferencesResponse(
            reply_style=prefs.reply_style,
            input_corrections=prefs.input_corrections or {},
        )

    @app.get("/email/settings", response_model=EmailSettingsResponse)
    def get_email_settings() -> EmailSettingsResponse:
        settings = email_service.get_settings(include_secret=False)
        return EmailSettingsResponse(
            smtp_host=str(settings.get("smtp_host", "")),
            smtp_port=int(settings.get("smtp_port", 587)),
            username=str(settings.get("username", "")),
            from_email=str(settings.get("from_email", "")),
            use_tls=bool(settings.get("use_tls", True)),
            configured=bool(settings.get("configured", False)),
        )

    @app.put("/email/settings", response_model=EmailSettingsResponse)
    def set_email_settings(payload: EmailSettingsRequest) -> EmailSettingsResponse:
        settings = email_service.update_settings(
            {
                "smtp_host": payload.smtp_host,
                "smtp_port": payload.smtp_port,
                "username": payload.username,
                "password": payload.password,
                "from_email": payload.from_email or "",
                "use_tls": payload.use_tls,
            }
        )
        return EmailSettingsResponse(
            smtp_host=str(settings.get("smtp_host", "")),
            smtp_port=int(settings.get("smtp_port", 587)),
            username=str(settings.get("username", "")),
            from_email=str(settings.get("from_email", "")),
            use_tls=bool(settings.get("use_tls", True)),
            configured=bool(settings.get("configured", False)),
        )

    @app.post("/email/send", response_model=EmailSendResponse)
    def send_email(payload: EmailSendRequest) -> EmailSendResponse:
        ok, message = email_service.send_email(
            to_email=payload.to_email,
            subject=payload.subject,
            body=payload.body,
        )
        return EmailSendResponse(ok=ok, message=message)

    @app.get("/email/contacts", response_model=EmailContactListResponse)
    def list_email_contacts() -> EmailContactListResponse:
        contacts = [
            EmailContactItem(name=item["name"], email=item["email"])
            for item in email_service.list_contacts()
        ]
        return EmailContactListResponse(contacts=contacts)

    @app.put("/email/contacts", response_model=EmailContactItem)
    def upsert_email_contact(payload: EmailContactUpsertRequest) -> EmailContactItem:
        try:
            saved = email_service.upsert_contact(name=payload.name, email=payload.email)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return EmailContactItem(name=saved["name"], email=saved["email"])

    @app.delete("/email/contacts/{name}", response_model=EmailContactDeleteResponse)
    def delete_email_contact(name: str) -> EmailContactDeleteResponse:
        removed = email_service.remove_contact(name=name)
        normalized = " ".join((name or "").lower().split())
        return EmailContactDeleteResponse(
            name=normalized,
            removed=removed,
            message="Removed." if removed else "Contact not found.",
        )

    @app.get("/skills", response_model=SkillListResponse)
    def list_skills() -> SkillListResponse:
        pending = [_skill_to_model(item) for item in skill_registry.list_pending()]
        installed = [_skill_to_model(item) for item in skill_registry.list_installed()]
        return SkillListResponse(pending=pending, installed=installed)

    @app.post("/skills/generate", response_model=SkillGenerateResponse)
    def generate_skill(payload: SkillGenerateRequest) -> SkillGenerateResponse:
        state.pending_skill_generation = True
        try:
            result = skill_generator.generate(payload.name, payload.description)
        except ValueError as exc:
            state.last_skill_verifier_status = str(exc)
            return SkillGenerateResponse(
                ok=False,
                skill=None,
                message=str(exc),
                preview=None,
                verifier_ok=False,
                verifier_report=str(exc),
            )
        finally:
            state.pending_skill_generation = False

        state.last_skill_verifier_status = result.verification.report
        if result.verification.ok:
            message = (
                f"Generated pending skill '{result.item.name}'. "
                f"Say 'install skill {result.item.skill_id}' or call /skills/install with confirmed=true."
            )
        else:
            message = (
                f"Generated pending skill '{result.item.name}', but verification failed. "
                "Review verifier_report before re-generating."
            )
        return SkillGenerateResponse(
            ok=result.verification.ok,
            skill=_skill_to_model(result.item),
            message=message,
            preview=result.preview,
            verifier_ok=result.verification.ok,
            verifier_report=result.verification.report,
        )

    @app.get("/skills/pending/{skill_id}", response_model=SkillPendingDetailResponse)
    def get_pending_skill(skill_id: str) -> SkillPendingDetailResponse:
        detail = skill_registry.get_pending_detail(skill_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Pending skill not found.")
        return SkillPendingDetailResponse(
            skill=_skill_to_model(detail.item),
            manifest=detail.manifest,
            skill_source=detail.skill_source,
            tests_source=detail.tests_source,
        )

    @app.post("/skills/install", response_model=SkillInstallResponse)
    def install_skill(payload: SkillInstallRequest) -> SkillInstallResponse:
        pending = skill_registry.get_pending(payload.skill_id)
        if pending is None:
            raise HTTPException(status_code=404, detail="Pending skill not found.")
        if not pending.verified:
            return SkillInstallResponse(
                ok=False,
                message=pending.verifier_report or "Verification failed.",
                skill=_skill_to_model(pending),
            )
        if not payload.confirmed:
            return SkillInstallResponse(
                ok=False,
                message="Install blocked. Set confirmed=true to install.",
                skill=_skill_to_model(pending),
            )
        installed = skill_registry.install_pending(payload.skill_id)
        loaded_count, errors = skill_registry.reload()
        if errors:
            state.last_skill_verifier_status = "; ".join(errors[:2])
        else:
            state.last_skill_verifier_status = f"Loaded {loaded_count} skill(s)."
        return SkillInstallResponse(
            ok=True,
            message=f"Installed skill {installed.name}.",
            skill=_skill_to_model(installed),
        )

    @app.delete("/skills/{skill_name}", response_model=SkillRemoveResponse)
    def remove_skill(skill_name: str) -> SkillRemoveResponse:
        removed = skill_registry.remove_installed(skill_name)
        if removed is None:
            return SkillRemoveResponse(
                ok=False,
                message="Installed skill not found.",
                removed=None,
            )
        loaded_count, errors = skill_registry.reload()
        if errors:
            state.last_skill_verifier_status = "; ".join(errors[:2])
        else:
            state.last_skill_verifier_status = f"Loaded {loaded_count} skill(s)."
        return SkillRemoveResponse(
            ok=True,
            message=f"Removed skill {removed.name}.",
            removed=removed.slug,
        )

    @app.post("/skills/reload", response_model=SkillReloadResponse)
    def reload_skills() -> SkillReloadResponse:
        loaded_count, errors = skill_registry.reload()
        if errors:
            state.last_skill_verifier_status = "; ".join(errors[:2])
            return SkillReloadResponse(
                ok=False,
                message=f"Reloaded with {len(errors)} error(s).",
                loaded=loaded_count,
                errors=errors,
            )
        state.last_skill_verifier_status = f"Loaded {loaded_count} skill(s)."
        return SkillReloadResponse(
            ok=True,
            message="Skills reloaded.",
            loaded=loaded_count,
            errors=[],
        )

    @app.post("/tts/speak", response_model=TTSSpeakResponse)
    def tts_speak(payload: TTSSpeakRequest) -> TTSSpeakResponse:
        result = tts_service.speak(payload.text)
        if result.started:
            state.last_tts_text = payload.text
            state.last_tts_started_at = datetime.now(timezone.utc)
            state.last_tts_speech_id = result.speech_id
        return TTSSpeakResponse(
            started=result.started,
            speech_id=result.speech_id or None,
            message=result.message,
        )

    @app.post("/tts/stop", response_model=TTSStopResponse)
    def tts_stop() -> TTSStopResponse:
        result = tts_service.stop_speaking(reason="stop")
        return TTSStopResponse(
            stopped=result.stopped,
            speech_id=result.speech_id,
            reason=result.reason,
        )

    @app.get("/alarms", response_model=AlarmListResponse)
    def list_alarms() -> AlarmListResponse:
        alarms, active_alarm_id = alarm_service.list_alarms()
        now_utc = datetime.now(timezone.utc)
        items = [
            AlarmItem(
                alarm_id=item.alarm_id,
                scheduled_for_utc=item.scheduled_for_utc,
                scheduled_for_local=_format_alarm_local(item.scheduled_for_utc),
                created_at_utc=item.created_at_utc,
                status=item.status,
                reminder_sent=item.reminder_sent,
                is_active=item.alarm_id == active_alarm_id,
                seconds_remaining=max(
                    0,
                    int((item.scheduled_for_utc - now_utc).total_seconds()),
                ),
            )
            for item in alarms
        ]
        return AlarmListResponse(alarms=items, active_alarm_id=active_alarm_id)

    @app.post("/alarms/stop", response_model=AlarmActionResponse)
    def stop_alarm() -> AlarmActionResponse:
        ok, message = alarm_service.stop_active_alarm()
        return AlarmActionResponse(ok=ok, message=message)

    @app.delete("/alarms/{alarm_id}", response_model=AlarmActionResponse)
    def cancel_alarm(alarm_id: str) -> AlarmActionResponse:
        ok, message = alarm_service.cancel_alarm(alarm_id)
        return AlarmActionResponse(
            ok=ok,
            message=message,
            alarm_id=alarm_id if ok else None,
        )

    @app.post("/gesture/process", response_model=GestureProcessResponse)
    def process_gesture(payload: GestureProcessRequest) -> GestureProcessResponse:
        if not gesture_service.running:
            return GestureProcessResponse(
                handled=False,
                enabled=False,
                message="Gesture service is not running.",
            )
        message = gesture_service.process_gesture(payload.motion)
        return GestureProcessResponse(
            handled=True,
            enabled=gesture_service.enabled,
            message=message,
        )

    @app.get("/settings/actions", response_model=ActionModeResponse)
    def get_action_mode() -> ActionModeResponse:
        return ActionModeResponse(
            dry_run=action_executor.dry_run,
            message=(
                "Dry run is enabled. Danny will simulate actions."
                if action_executor.dry_run
                else "Dry run is disabled. Danny will control your PC."
            ),
        )

    @app.put("/settings/actions", response_model=ActionModeResponse)
    def set_action_mode(payload: ActionModeRequest) -> ActionModeResponse:
        action_executor.set_dry_run(payload.dry_run)
        persisted = load_config_payload(config.config_file)
        persisted["actions_dry_run"] = bool(payload.dry_run)
        save_config_payload(persisted, config.config_file)
        return ActionModeResponse(
            dry_run=action_executor.dry_run,
            message=(
                "Dry run enabled. Danny will simulate actions."
                if action_executor.dry_run
                else "Dry run disabled. Danny will control your PC."
            ),
        )

    @app.get("/settings/apps", response_model=AppShortcutListResponse)
    def list_app_shortcuts() -> AppShortcutListResponse:
        shortcuts = action_executor.list_app_shortcuts()
        items = [
            AppShortcutItem(name=name, command=list(command))
            for name, command in sorted(shortcuts.items(), key=lambda x: x[0])
        ]
        return AppShortcutListResponse(shortcuts=items)

    @app.put("/settings/apps", response_model=AppShortcutItem)
    def upsert_app_shortcut(payload: AppShortcutUpsertRequest) -> AppShortcutItem:
        name = payload.name.strip().lower()
        path = payload.path.strip().strip('"').strip("'")
        args = [
            arg.strip().strip('"').strip("'")
            for arg in payload.args
            if arg.strip().strip('"').strip("'")
        ]
        if not name:
            raise HTTPException(status_code=400, detail="name is required")
        if not path:
            raise HTTPException(status_code=400, detail="path is required")

        command = [path, *args]
        action_executor.upsert_app_shortcut(name=name, command=command)

        persisted = load_config_payload(config.config_file)
        app_aliases = persisted.get("app_aliases", {})
        if not isinstance(app_aliases, dict):
            app_aliases = {}
        app_aliases[name] = command
        persisted["app_aliases"] = app_aliases
        save_config_payload(persisted, config.config_file)
        return AppShortcutItem(name=name, command=command)

    @app.delete("/settings/apps/{name}", response_model=AppShortcutDeleteResponse)
    def delete_app_shortcut(name: str) -> AppShortcutDeleteResponse:
        normalized = name.strip().lower()
        removed = action_executor.remove_app_shortcut(normalized)
        if removed:
            persisted = load_config_payload(config.config_file)
            app_aliases = persisted.get("app_aliases", {})
            if isinstance(app_aliases, dict):
                app_aliases.pop(normalized, None)
                persisted["app_aliases"] = app_aliases
                save_config_payload(persisted, config.config_file)
        return AppShortcutDeleteResponse(
            name=normalized,
            removed=removed,
            message="Removed." if removed else "Shortcut not found.",
        )

    def _activate_conversation(now: datetime | None = None) -> None:
        start = now or datetime.now(timezone.utc)
        state.conversation_active_until = start + timedelta(
            seconds=config.conversation_session_seconds
        )

    def _conversation_seconds_remaining(now: datetime | None = None) -> int:
        if not state.conversation_active_until:
            return 0
        current = now or datetime.now(timezone.utc)
        remaining = int((state.conversation_active_until - current).total_seconds())
        return max(0, remaining)

    return app
