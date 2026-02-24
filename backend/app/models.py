from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    timestamp_utc: datetime


class AssistantStatus(BaseModel):
    app_name: str
    version: str
    wake_word: str
    gesture_enabled: bool
    speech_enabled: bool
    llm_loaded: bool
    memory_enabled: bool = True
    memory_fact_count: int = 0
    conversation_active: bool = False
    conversation_seconds_remaining: int = 0
    pending_write: bool = False
    pending_media: bool = False
    sleeping: bool = False
    writing_in_progress: bool = False
    writing_generation_in_progress: bool = False
    wake_service_running: bool
    stt_service_running: bool
    gesture_service_running: bool
    gesture_runtime_ready: bool = False
    gesture_last_action: str | None = None
    gesture_last_error: str | None = None
    tts_service_running: bool
    tts_playing: bool
    tts_speech_id: str | None = None
    tts_backend_active: str = "edge-tts"
    tts_last_error: str | None = None
    tts_resume_available: bool = False
    actions_dry_run: bool = True
    pending_confirmation: bool = False
    pending_email: bool = False
    pending_skill_generation: bool = False
    pending_skill_install: bool = False
    installed_skill_count: int = 0
    last_skill_verifier_status: str | None = None
    alarms_count: int = 0
    alarm_active: bool = False
    active_alarm_id: str | None = None
    emotion_runtime_ready: bool = False
    emotion_last_label: str | None = None
    emotion_last_confidence: float | None = None
    emotion_last_error: str | None = None
    emotion_checked_at_utc: datetime | None = None


class IntentType(str, Enum):
    OPEN = "open"
    OPEN_INBOX = "open_inbox"
    SCREEN_HELP = "screen_help"
    WINDOW_MANAGE = "window_manage"
    SEARCH_WEB = "search_web"
    SEARCH_YOUTUBE = "search_youtube"
    PLAY_YOUTUBE = "play_youtube"
    PLAY_SPOTIFY = "play_spotify"
    PAUSE_MEDIA = "pause_media"
    SCROLL_UP = "scroll_up"
    SCROLL_DOWN = "scroll_down"
    CLICK_TARGET = "click_target"
    VOLUME_UP = "volume_up"
    VOLUME_DOWN = "volume_down"
    VOLUME_SET = "volume_set"
    VOLUME_MUTE = "volume_mute"
    VOLUME_UNMUTE = "volume_unmute"
    TYPE_TEXT = "type_text"
    WRITE_REQUEST = "write_request"
    STOP_WRITING = "stop_writing"
    CONTINUE = "continue"
    BACKSPACE = "backspace"
    UNDO = "undo"
    DELETE_WORD = "delete_word"
    SEND = "send"
    CLEAR_EVERYTHING = "clear_everything"
    TIME_QUERY = "time_query"
    SLEEP = "sleep"
    WAKE = "wake"
    MEMORY_SAVE = "memory_save"
    MEMORY_RECALL = "memory_recall"
    MEMORY_FORGET = "memory_forget"
    TODO_ADD = "todo_add"
    TODO_LIST = "todo_list"
    TODO_DONE = "todo_done"
    TODO_REMOVE = "todo_remove"
    TODO_CLEAR = "todo_clear"
    EMAIL_SEND = "email_send"
    REMINDER_SET = "reminder_set"
    REMINDER_LIST = "reminder_list"
    REMINDER_CANCEL = "reminder_cancel"
    REPLY_STYLE_SET = "reply_style_set"
    CORRECTION_ADD = "correction_add"
    CORRECTION_REMOVE = "correction_remove"
    CORRECTION_LIST = "correction_list"
    GESTURE_ON = "gesture_on"
    GESTURE_OFF = "gesture_off"
    SKILL_GENERATE = "skill_generate"
    SKILL_INSTALL = "skill_install"
    SKILL_LIST = "skill_list"
    SKILL_REMOVE = "skill_remove"
    SKILL_RELOAD = "skill_reload"
    ALARM_SET = "alarm_set"
    ALARM_CANCEL = "alarm_cancel"
    ALARM_STOP = "alarm_stop"
    WEATHER_QUERY = "weather_query"
    EMOTION_CHECK = "emotion_check"
    UNKNOWN = "unknown"


class CommandRequest(BaseModel):
    text: str


class CommandResponse(BaseModel):
    raw_text: str
    normalized_text: str
    intent: IntentType
    target: str | None = None
    query: str | None = None
    assistant_reply: str
    gesture_enabled: bool
    action_executed: bool = False
    action_success: bool | None = None
    action_detail: str | None = None


class EmotionCheckResponse(BaseModel):
    ok: bool
    label: str | None = None
    confidence: float | None = None
    message: str
    error_code: str | None = None
    gesture_temporarily_paused: bool = False


class PathStatus(BaseModel):
    path: str
    exists: bool


class ConfigResponse(BaseModel):
    config_file: str
    wake_word: str
    actions_dry_run: bool
    llm_enabled: bool
    llm_runtime: str
    llm_runtime_model: str
    llm_api_base: str
    llm_timeout_seconds: float
    llm_num_ctx: int
    llm_num_predict: int
    llm_temperature: float
    conversation_session_seconds: int
    memory_enabled: bool
    memory_auto_capture: bool
    barge_in_enabled: bool
    memory_db_path: PathStatus
    llm_model_dir: PathStatus
    stt_model_dir: PathStatus
    tts_voice_model_path: PathStatus
    tts_voice_config_path: PathStatus
    tts_backend: str
    piper_exe_path: PathStatus
    edge_tts_voice: str
    wake_model_path: PathStatus
    gesture_model_path: PathStatus
    weather_cache_ttl_seconds: int
    weather_timeout_seconds: float
    emotion_model_json_path: PathStatus
    emotion_model_weights_path: PathStatus
    emotion_camera_index: int
    emotion_sample_seconds: float


class VoiceProcessRequest(BaseModel):
    utterance: str


class VoiceProcessResponse(BaseModel):
    wake_detected: bool
    wake_phrase: str | None = None
    transcribed_text: str
    command: CommandResponse | None = None
    note: str
    tts_interrupted: bool = False
    tts_interrupt_reason: str | None = None
    tts_interrupt_speech_id: str | None = None


class GestureProcessRequest(BaseModel):
    motion: str


class GestureProcessResponse(BaseModel):
    handled: bool
    enabled: bool
    message: str


class TTSSpeakRequest(BaseModel):
    text: str


class TTSSpeakResponse(BaseModel):
    started: bool
    speech_id: str | None = None
    message: str


class TTSStopResponse(BaseModel):
    stopped: bool
    speech_id: str | None = None
    reason: str


class AppShortcutUpsertRequest(BaseModel):
    name: str
    path: str
    args: list[str] = []


class AppShortcutItem(BaseModel):
    name: str
    command: list[str]


class AppShortcutListResponse(BaseModel):
    shortcuts: list[AppShortcutItem]


class AppShortcutDeleteResponse(BaseModel):
    name: str
    removed: bool
    message: str


class ActionModeRequest(BaseModel):
    dry_run: bool


class ActionModeResponse(BaseModel):
    dry_run: bool
    message: str


class MemoryImportRequest(BaseModel):
    text: str


class MemoryFactValues(BaseModel):
    field: str
    values: list[str]


class MemoryImportResponse(BaseModel):
    saved_count: int
    message: str
    saved: list[MemoryFactValues]


class MemorySnapshotResponse(BaseModel):
    fact_count: int
    facts: list[MemoryFactValues]


class AlarmItem(BaseModel):
    alarm_id: str
    scheduled_for_utc: datetime
    scheduled_for_local: str
    created_at_utc: datetime
    status: str
    reminder_sent: bool
    is_active: bool
    seconds_remaining: int


class AlarmListResponse(BaseModel):
    alarms: list[AlarmItem]
    active_alarm_id: str | None = None


class AlarmActionResponse(BaseModel):
    ok: bool
    message: str
    alarm_id: str | None = None


class TodoItemModel(BaseModel):
    task_id: str
    text: str
    created_at_utc: datetime
    done: bool
    done_at_utc: datetime | None = None


class TodoListResponse(BaseModel):
    tasks: list[TodoItemModel]


class TodoCreateRequest(BaseModel):
    text: str


class TodoActionRequest(BaseModel):
    selector: str


class TodoActionResponse(BaseModel):
    ok: bool
    message: str
    item: TodoItemModel | None = None
    affected: int | None = None


class ReminderItemModel(BaseModel):
    reminder_id: str
    message: str
    remind_at_utc: datetime
    created_at_utc: datetime
    status: str
    spoken_at_utc: datetime | None = None
    remind_at_local: str
    seconds_remaining: int


class ReminderListResponse(BaseModel):
    reminders: list[ReminderItemModel]


class ReminderCreateRequest(BaseModel):
    message: str
    when: str


class ReminderActionResponse(BaseModel):
    ok: bool
    message: str
    item: ReminderItemModel | None = None


class EmailSettingsRequest(BaseModel):
    smtp_host: str
    smtp_port: int
    username: str
    password: str
    from_email: str | None = None
    use_tls: bool = True


class EmailSettingsResponse(BaseModel):
    smtp_host: str
    smtp_port: int
    username: str
    from_email: str
    use_tls: bool
    configured: bool


class EmailSendRequest(BaseModel):
    to_email: str
    subject: str
    body: str


class EmailSendResponse(BaseModel):
    ok: bool
    message: str


class EmailContactItem(BaseModel):
    name: str
    email: str


class EmailContactUpsertRequest(BaseModel):
    name: str
    email: str


class EmailContactListResponse(BaseModel):
    contacts: list[EmailContactItem]


class EmailContactDeleteResponse(BaseModel):
    name: str
    removed: bool
    message: str


class PreferencesResponse(BaseModel):
    reply_style: str
    input_corrections: dict[str, str]


class ReplyStyleRequest(BaseModel):
    style: str


class CorrectionRequest(BaseModel):
    wrong: str
    right: str


class CorrectionRemoveRequest(BaseModel):
    wrong: str


class SkillItemModel(BaseModel):
    skill_id: str
    name: str
    slug: str
    description: str
    status: str
    created_at_utc: datetime
    verified: bool = False
    verifier_report: str | None = None
    trigger_hints: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)


class SkillGenerateRequest(BaseModel):
    name: str
    description: str


class SkillGenerateResponse(BaseModel):
    ok: bool
    skill: SkillItemModel | None = None
    message: str
    preview: str | None = None
    verifier_ok: bool = False
    verifier_report: str | None = None


class SkillPendingDetailResponse(BaseModel):
    skill: SkillItemModel
    manifest: dict[str, object]
    skill_source: str
    tests_source: str | None = None


class SkillInstallRequest(BaseModel):
    skill_id: str
    confirmed: bool = False


class SkillInstallResponse(BaseModel):
    ok: bool
    message: str
    skill: SkillItemModel | None = None


class SkillListResponse(BaseModel):
    pending: list[SkillItemModel]
    installed: list[SkillItemModel]


class SkillReloadResponse(BaseModel):
    ok: bool
    message: str
    loaded: int
    errors: list[str] = Field(default_factory=list)


class SkillRemoveResponse(BaseModel):
    ok: bool
    message: str
    removed: str | None = None
