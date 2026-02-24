from dataclasses import dataclass, field
from datetime import datetime

from .models import IntentType


@dataclass
class PendingConfirmation:
    intent: IntentType
    raw_text: str
    normalized_text: str
    target: str | None = None
    query: str | None = None
    prompt: str = ""


@dataclass
class PendingEmailDraft:
    to_label: str | None
    to_email: str
    subject: str | None = None
    body: str | None = None
    awaiting_subject_details: bool = False
    awaiting_body_details: bool = False
    subject_generation_request: str | None = None
    body_generation_request: str | None = None


@dataclass
class PendingSkillInstall:
    skill_id: str
    skill_name: str


@dataclass
class RuntimeState:
    gesture_enabled: bool = False
    speech_enabled: bool = True
    llm_loaded: bool = False
    conversation_active_until: datetime | None = None
    pending_write_request: str | None = None
    pending_media_provider: str | None = None
    pending_media_query: str | None = None
    pending_media_options: list[tuple[str, str]] | None = None
    pending_email_draft: PendingEmailDraft | None = None
    pending_skill_generation: bool = False
    pending_skill_install: PendingSkillInstall | None = None
    last_skill_verifier_status: str | None = None
    sleeping: bool = False
    writing_in_progress: bool = False
    writing_generation_in_progress: bool = False
    write_stop_requested: bool = False
    write_cancel_requested: bool = False
    pending_confirmation: PendingConfirmation | None = None
    last_voice_text: str | None = None
    last_voice_at: datetime | None = None
    last_tts_text: str | None = None
    last_tts_started_at: datetime | None = None
    last_tts_speech_id: str | None = None
    emotion_runtime_ready: bool = False
    emotion_last_label: str | None = None
    emotion_last_confidence: float | None = None
    emotion_last_error: str | None = None
    emotion_checked_at_utc: datetime | None = None
    recent_turns: list[tuple[str, str]] = field(default_factory=list)
