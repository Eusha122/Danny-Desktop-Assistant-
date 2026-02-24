import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.config import get_default_config_payload


def main() -> None:
    config_dir = Path("config")
    config_dir.mkdir(parents=True, exist_ok=True)

    config_path = config_dir / "settings.json"
    example_path = config_dir / "settings.example.json"

    payload = get_default_config_payload()

    if not config_path.exists():
        config_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        print(f"Created {config_path}")
    else:
        print(f"Skipped existing {config_path}")

    example_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {example_path}")

    models_dir = Path(payload["models_dir"])
    (models_dir / "llm").mkdir(parents=True, exist_ok=True)
    (models_dir / "stt").mkdir(parents=True, exist_ok=True)
    (models_dir / "tts").mkdir(parents=True, exist_ok=True)
    (models_dir / "wake").mkdir(parents=True, exist_ok=True)
    (models_dir / "gesture").mkdir(parents=True, exist_ok=True)
    print("Ensured model directories under models/")


if __name__ == "__main__":
    main()
