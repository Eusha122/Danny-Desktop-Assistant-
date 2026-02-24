from pathlib import Path
import tempfile
import unittest

from app.services.emotion import EmotionService


class EmotionServiceTests(unittest.TestCase):
    def test_status_defaults(self) -> None:
        service = EmotionService(
            model_json_path=Path("missing.json"),
            model_weights_path=Path("missing.h5"),
        )
        status = service.status()
        self.assertFalse(status.runtime_ready)
        self.assertIsNone(status.last_label)
        self.assertIsNone(status.last_confidence)
        self.assertIsNone(status.last_error)
        self.assertIsNone(status.checked_at_utc)

    def test_analyze_with_missing_model_files(self) -> None:
        service = EmotionService(
            model_json_path=Path("missing.json"),
            model_weights_path=Path("missing.h5"),
        )
        result = service.analyze()
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "model_unavailable")
        self.assertIn("isn't ready", result.message.lower())

        status = service.status()
        self.assertFalse(status.runtime_ready)
        self.assertIsNotNone(status.last_error)
        assert status.last_error is not None
        self.assertIn("missing", status.last_error.lower())
        self.assertIsNotNone(status.checked_at_utc)

    def test_analyze_with_present_files_but_missing_keras(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_json = Path(tmp) / "facialemotionmodel.json"
            model_h5 = Path(tmp) / "facialemotionmodel.h5"
            model_json.write_text("{}", encoding="utf-8")
            model_h5.write_text("stub", encoding="utf-8")

            service = EmotionService(
                model_json_path=model_json,
                model_weights_path=model_h5,
            )
            result = service.analyze()

            # In minimal environments without keras/tensorflow, this should fail gracefully.
            if not result.ok:
                self.assertEqual(result.error_code, "model_unavailable")
                self.assertIn("isn't ready", result.message.lower())


if __name__ == "__main__":
    unittest.main()
