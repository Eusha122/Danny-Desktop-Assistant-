import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AppConfig:
    app_name: str = "Danny Assistant"
    version: str = "0.1.0"
    config_file: Path = Path("config/settings.json")
    wake_word: str = "danny"
    default_host: str = "127.0.0.1"
    default_port: int = 8000
    models_dir: Path = Path("models")
    llm_runtime: str = "ollama"
    # gpt-oss:20b can be too heavy for many PCs; keep the default conservative.
    llm_runtime_model: str = "llama3.2:3b"
    llm_api_base: str = "http://127.0.0.1:11434"
    llm_timeout_seconds: float = 120.0
    llm_enabled: bool = True
    llm_num_ctx: int = 1024
    llm_num_predict: int = 256
    llm_temperature: float = 0.2
    llm_model_dir: Path = Path("models/llm/gpt-oss-20b")
    conversation_session_seconds: int = 120
    memory_enabled: bool = True
    memory_auto_capture: bool = True
    memory_db_path: Path = Path("config/memory.db")
    barge_in_enabled: bool = True
    stt_model_dir: Path = Path("models/stt/faster-whisper-base")
    tts_voice_model_path: Path = Path("models/tts/en_US-amy-medium.onnx")
    tts_voice_config_path: Path = Path("models/tts/en_US-amy-medium.onnx.json")
    # TTS backend is edge_tts-only in current runtime.
    tts_backend: str = "edge_tts"
    piper_exe_path: Path = Path("models/tts/piper/piper.exe")
    # edge-tts: free(ish) neural voices via Microsoft service (internet required).
    edge_tts_voice: str = "en-US-GuyNeural"
    wake_model_path: Path = Path("models/wake/danny.onnx")
    actions_dry_run: bool = True
    app_aliases: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "notepad": ("notepad.exe",),
            "calculator": ("calc.exe",),
            "cmd": ("cmd.exe",),
            "powershell": ("powershell.exe",),
        }
    )
    site_aliases: dict[str, str] = field(
        default_factory=lambda: {
            "youtube": "https://www.youtube.com",
            "facebook": "https://www.facebook.com",
            "google": "https://www.google.com",
            "gmail": "https://mail.google.com",
            "github": "https://github.com",
            "spotify": "https://open.spotify.com",
            "instagram": "https://www.instagram.com",
            "google docs": "https://docs.google.com",
            "codeforces": "https://codeforces.com",
            "chatgpt": "https://chatgpt.com",
            "safeshare": "https://safeshare.co",
            "eusha web": "https://eusha.vercel.app",
        }
    )
    gesture_model_path: Path = Path("models/gesture/hand-gesture.onnx")
    weather_cache_ttl_seconds: int = 600
    weather_timeout_seconds: float = 8.0
    emotion_model_json_path: Path = Path("Emotion detector ai/facialemotionmodel.json")
    emotion_model_weights_path: Path = Path("Emotion detector ai/facialemotionmodel.h5")
    emotion_camera_index: int = 0
    emotion_sample_seconds: float = 1.5


def load_app_config(config_file: Path | None = None) -> AppConfig:
    defaults = AppConfig()
    target_config_file = config_file or defaults.config_file
    target_config_file = _resolve_path(target_config_file)

    if not target_config_file.exists():
        return defaults

    raw = json.loads(target_config_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config file must contain a JSON object.")

    app_aliases = raw.get("app_aliases", defaults.app_aliases)
    site_aliases = raw.get("site_aliases", defaults.site_aliases)

    return AppConfig(
        app_name=_get_str(raw, "app_name", defaults.app_name),
        version=_get_str(raw, "version", defaults.version),
        config_file=target_config_file,
        wake_word=_get_str(raw, "wake_word", defaults.wake_word),
        default_host=_get_str(raw, "default_host", defaults.default_host),
        default_port=_get_int(raw, "default_port", defaults.default_port),
        models_dir=_resolve_path(_get_path(raw, "models_dir", defaults.models_dir)),
        llm_runtime=_get_str(raw, "llm_runtime", defaults.llm_runtime),
        llm_runtime_model=_get_str(
            raw, "llm_runtime_model", defaults.llm_runtime_model
        ),
        llm_api_base=_get_str(raw, "llm_api_base", defaults.llm_api_base),
        llm_timeout_seconds=_get_float(
            raw, "llm_timeout_seconds", defaults.llm_timeout_seconds
        ),
        llm_enabled=_get_bool(raw, "llm_enabled", defaults.llm_enabled),
        llm_num_ctx=_get_int(raw, "llm_num_ctx", defaults.llm_num_ctx),
        llm_num_predict=_get_int(raw, "llm_num_predict", defaults.llm_num_predict),
        llm_temperature=_get_float(raw, "llm_temperature", defaults.llm_temperature),
        llm_model_dir=_resolve_path(
            _get_path(raw, "llm_model_dir", defaults.llm_model_dir)
        ),
        conversation_session_seconds=_get_int(
            raw, "conversation_session_seconds", defaults.conversation_session_seconds
        ),
        memory_enabled=_get_bool(raw, "memory_enabled", defaults.memory_enabled),
        memory_auto_capture=_get_bool(
            raw, "memory_auto_capture", defaults.memory_auto_capture
        ),
        memory_db_path=_resolve_path(
            _get_path(raw, "memory_db_path", defaults.memory_db_path)
        ),
        barge_in_enabled=_get_bool(raw, "barge_in_enabled", defaults.barge_in_enabled),
        stt_model_dir=_resolve_path(
            _get_path(raw, "stt_model_dir", defaults.stt_model_dir)
        ),
        tts_voice_model_path=_resolve_path(
            _get_path(raw, "tts_voice_model_path", defaults.tts_voice_model_path)
        ),
        tts_voice_config_path=_resolve_path(
            _get_path(raw, "tts_voice_config_path", defaults.tts_voice_config_path)
        ),
        tts_backend=_get_str(raw, "tts_backend", defaults.tts_backend),
        piper_exe_path=_resolve_path(
            _get_path(raw, "piper_exe_path", defaults.piper_exe_path)
        ),
        edge_tts_voice=_get_str(raw, "edge_tts_voice", defaults.edge_tts_voice),
        wake_model_path=_resolve_path(
            _get_path(raw, "wake_model_path", defaults.wake_model_path)
        ),
        gesture_model_path=_resolve_path(
            _get_path(raw, "gesture_model_path", defaults.gesture_model_path)
        ),
        weather_cache_ttl_seconds=_get_int(
            raw,
            "weather_cache_ttl_seconds",
            defaults.weather_cache_ttl_seconds,
        ),
        weather_timeout_seconds=_get_float(
            raw,
            "weather_timeout_seconds",
            defaults.weather_timeout_seconds,
        ),
        emotion_model_json_path=_resolve_path(
            _get_path(
                raw,
                "emotion_model_json_path",
                defaults.emotion_model_json_path,
            )
        ),
        emotion_model_weights_path=_resolve_path(
            _get_path(
                raw,
                "emotion_model_weights_path",
                defaults.emotion_model_weights_path,
            )
        ),
        emotion_camera_index=_get_int(
            raw,
            "emotion_camera_index",
            defaults.emotion_camera_index,
        ),
        emotion_sample_seconds=_get_float(
            raw,
            "emotion_sample_seconds",
            defaults.emotion_sample_seconds,
        ),
        actions_dry_run=_get_bool(raw, "actions_dry_run", defaults.actions_dry_run),
        app_aliases=_coerce_app_aliases(app_aliases),
        site_aliases=_coerce_site_aliases(site_aliases),
    )


def get_default_config_payload() -> dict[str, Any]:
    defaults = AppConfig()
    return {
        "app_name": defaults.app_name,
        "version": defaults.version,
        "wake_word": defaults.wake_word,
        "default_host": defaults.default_host,
        "default_port": defaults.default_port,
        "models_dir": str(defaults.models_dir),
        "llm_runtime": defaults.llm_runtime,
        "llm_runtime_model": defaults.llm_runtime_model,
        "llm_api_base": defaults.llm_api_base,
        "llm_timeout_seconds": defaults.llm_timeout_seconds,
        "llm_enabled": defaults.llm_enabled,
        "llm_num_ctx": defaults.llm_num_ctx,
        "llm_num_predict": defaults.llm_num_predict,
        "llm_temperature": defaults.llm_temperature,
        "llm_model_dir": str(defaults.llm_model_dir),
        "conversation_session_seconds": defaults.conversation_session_seconds,
        "memory_enabled": defaults.memory_enabled,
        "memory_auto_capture": defaults.memory_auto_capture,
        "memory_db_path": str(defaults.memory_db_path),
        "barge_in_enabled": defaults.barge_in_enabled,
        "stt_model_dir": str(defaults.stt_model_dir),
        "tts_voice_model_path": str(defaults.tts_voice_model_path),
        "tts_voice_config_path": str(defaults.tts_voice_config_path),
        "tts_backend": defaults.tts_backend,
        "piper_exe_path": str(defaults.piper_exe_path),
        "edge_tts_voice": defaults.edge_tts_voice,
        "wake_model_path": str(defaults.wake_model_path),
        "gesture_model_path": str(defaults.gesture_model_path),
        "weather_cache_ttl_seconds": defaults.weather_cache_ttl_seconds,
        "weather_timeout_seconds": defaults.weather_timeout_seconds,
        "emotion_model_json_path": str(defaults.emotion_model_json_path),
        "emotion_model_weights_path": str(defaults.emotion_model_weights_path),
        "emotion_camera_index": defaults.emotion_camera_index,
        "emotion_sample_seconds": defaults.emotion_sample_seconds,
        "actions_dry_run": defaults.actions_dry_run,
        "app_aliases": {k: list(v) for k, v in defaults.app_aliases.items()},
        "site_aliases": defaults.site_aliases,
    }


def _coerce_app_aliases(value: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, dict):
        raise ValueError("app_aliases must be an object.")
    aliases: dict[str, tuple[str, ...]] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("app_aliases keys must be strings.")
        if isinstance(item, str):
            aliases[key.lower()] = (item,)
            continue
        if isinstance(item, (list, tuple)):
            parts: list[str] = []
            for part in item:
                if not isinstance(part, str):
                    raise ValueError("app_aliases values must be strings.")
                parts.append(part)
            if not parts:
                raise ValueError("app_aliases values cannot be empty.")
            aliases[key.lower()] = tuple(parts)
            continue
        raise ValueError("app_aliases values must be a string or list.")
    return aliases


def _coerce_site_aliases(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("site_aliases must be an object.")
    aliases: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise ValueError("site_aliases keys and values must be strings.")
        aliases[key.lower()] = item
    return aliases


def _get_path(raw: dict[str, Any], key: str, default: Path) -> Path:
    value = raw.get(key, str(default))
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string path.")
    return Path(value)


def _get_str(raw: dict[str, Any], key: str, default: str) -> str:
    value = raw.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string.")
    return value


def _get_int(raw: dict[str, Any], key: str, default: int) -> int:
    value = raw.get(key, default)
    if not isinstance(value, int):
        raise ValueError(f"{key} must be an integer.")
    return value


def _get_float(raw: dict[str, Any], key: str, default: float) -> float:
    value = raw.get(key, default)
    if not isinstance(value, (float, int)):
        raise ValueError(f"{key} must be a number.")
    return float(value)


def _get_bool(raw: dict[str, Any], key: str, default: bool) -> bool:
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean.")
    return value


def _resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def load_config_payload(config_file: Path | None = None) -> dict[str, Any]:
    defaults = get_default_config_payload()
    target = _resolve_path(config_file or AppConfig().config_file)
    if not target.exists():
        return defaults
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config file must contain a JSON object.")
    merged = dict(defaults)
    merged.update(raw)
    return merged


def save_config_payload(payload: dict[str, Any], config_file: Path | None = None) -> Path:
    target = _resolve_path(config_file or AppConfig().config_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target
