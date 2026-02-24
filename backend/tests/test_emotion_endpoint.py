from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import AppConfig
from app.server import create_app


class EmotionEndpointTests(unittest.TestCase):
    def test_emotion_check_endpoint_contract(self) -> None:
        test_config = replace(
            AppConfig(),
            emotion_model_json_path=Path("nonexistent/emotion_model.json"),
            emotion_model_weights_path=Path("nonexistent/emotion_model.h5"),
        )
        with patch("app.server.load_app_config", return_value=test_config):
            app = create_app()
        with TestClient(app) as client:
            response = client.post("/emotion/check")
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertIn("ok", payload)
            self.assertIn("label", payload)
            self.assertIn("confidence", payload)
            self.assertIn("message", payload)
            self.assertIn("error_code", payload)
            self.assertIn("gesture_temporarily_paused", payload)

            status_payload = client.get("/status").json()
            self.assertIn("emotion_runtime_ready", status_payload)
            self.assertIn("emotion_last_label", status_payload)
            self.assertIn("emotion_last_confidence", status_payload)
            self.assertIn("emotion_last_error", status_payload)
            self.assertIn("emotion_checked_at_utc", status_payload)


if __name__ == "__main__":
    unittest.main()
