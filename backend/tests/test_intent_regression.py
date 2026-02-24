import unittest

from app.models import IntentType
from app.services.intent.router import IntentRouter


class IntentRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.router = IntentRouter(wake_word="danny")

    def test_existing_open_command_unchanged(self) -> None:
        parsed = self.router.parse("danny open youtube")
        self.assertEqual(parsed.intent, IntentType.OPEN)
        self.assertEqual(parsed.target, "youtube")

    def test_existing_reminder_command_unchanged(self) -> None:
        parsed = self.router.parse("danny remind me to drink water in 2 minutes")
        self.assertEqual(parsed.intent, IntentType.REMINDER_SET)
        self.assertIsNotNone(parsed.query)

    def test_new_skill_commands_parse(self) -> None:
        parsed_create = self.router.parse(
            "danny create skill weather_jacket that checks weather and jacket need"
        )
        self.assertEqual(parsed_create.intent, IntentType.SKILL_GENERATE)
        self.assertIn("|||", parsed_create.query or "")

        parsed_install = self.router.parse("danny install skill weather_jacket")
        self.assertEqual(parsed_install.intent, IntentType.SKILL_INSTALL)
        self.assertEqual(parsed_install.query, "weather_jacket")

    def test_weather_phrases_parse(self) -> None:
        parsed_weather = self.router.parse("danny what is the weather in new york")
        self.assertEqual(parsed_weather.intent, IntentType.WEATHER_QUERY)
        self.assertIn("weather", parsed_weather.query or "")

        parsed_weather_of = self.router.parse("danny how is the weather of rajshahi")
        self.assertEqual(parsed_weather_of.intent, IntentType.WEATHER_QUERY)

        parsed_wear = self.router.parse("danny should i wear socks in rajshahi")
        self.assertEqual(parsed_wear.intent, IntentType.WEATHER_QUERY)
        self.assertIn("wear", parsed_wear.query or "")

    def test_emotion_phrases_parse(self) -> None:
        parsed = self.router.parse("danny what is my mood")
        self.assertEqual(parsed.intent, IntentType.EMOTION_CHECK)

        parsed_direct = self.router.parse("danny am i sad")
        self.assertEqual(parsed_direct.intent, IntentType.EMOTION_CHECK)


if __name__ == "__main__":
    unittest.main()
