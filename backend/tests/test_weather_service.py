from pathlib import Path
import tempfile
import unittest
from urllib.error import URLError

from app.services.weather import WeatherService


def _open_meteo_success_fetcher(url: str, _timeout: float) -> dict:
    if "geocoding-api.open-meteo.com" in url:
        return {
            "results": [
                {
                    "name": "Dhaka",
                    "country": "Bangladesh",
                    "latitude": 23.8103,
                    "longitude": 90.4125,
                }
            ]
        }
    if "api.open-meteo.com" in url:
        return {
            "current": {
                "temperature_2m": 16.2,
                "wind_speed_10m": 10.0,
                "precipitation": 0.0,
                "weather_code": 1,
            }
        }
    raise URLError("unexpected-url")


def _wttr_success_fetcher(url: str, _timeout: float) -> dict:
    if "geocoding-api.open-meteo.com" in url or "api.open-meteo.com" in url:
        raise URLError("open-meteo-fail")
    if "wttr.in" in url:
        return {
            "current_condition": [
                {
                    "temp_C": "12",
                    "windspeedKmph": "8",
                    "precipMM": "0.0",
                    "weatherDesc": [{"value": "Partly cloudy"}],
                }
            ],
            "nearest_area": [
                {
                    "areaName": [{"value": "New York"}],
                    "country": [{"value": "United States"}],
                }
            ],
        }
    raise URLError("unexpected-url")


def _always_fail_fetcher(_url: str, _timeout: float) -> dict:
    raise URLError("network-down")


class WeatherServiceTests(unittest.TestCase):
    def test_open_meteo_success(self) -> None:
        service = WeatherService(
            fetch_json=_open_meteo_success_fetcher,
            cache_file=None,
        )
        result = service.handle_query("what is the weather in dhaka")
        self.assertTrue(result.ok)
        self.assertEqual(result.source, "open-meteo")
        self.assertIn("Dhaka", result.message)
        self.assertIn("C", result.message)
        self.assertNotIn("Location:", result.message)

    def test_fallback_to_wttr(self) -> None:
        service = WeatherService(
            fetch_json=_wttr_success_fetcher,
            cache_file=None,
        )
        result = service.handle_query("what is the weather in new york")
        self.assertTrue(result.ok)
        self.assertEqual(result.source, "wttr")
        self.assertIn("New York", result.message)

    def test_cache_used_when_providers_down(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "weather_cache.json"
            service_live = WeatherService(
                fetch_json=_open_meteo_success_fetcher,
                cache_file=cache_file,
            )
            seeded = service_live.handle_query("weather in dhaka")
            self.assertTrue(seeded.ok)

            service_offline = WeatherService(
                fetch_json=_always_fail_fetcher,
                cache_file=cache_file,
            )
            cached = service_offline.handle_query("weather in dhaka")
            self.assertTrue(cached.ok)
            self.assertTrue(cached.from_cache)
            self.assertIn("latest saved weather", cached.message.lower())

    def test_location_alias_normalization(self) -> None:
        urls: list[str] = []

        def capture_fetcher(url: str, timeout: float) -> dict:
            urls.append(url)
            return _open_meteo_success_fetcher(url, timeout)

        service = WeatherService(fetch_json=capture_fetcher, cache_file=None)
        service.handle_query("how is the weather in rachahi")
        geocode_urls = [item for item in urls if "geocoding-api.open-meteo.com" in item]
        self.assertTrue(geocode_urls)
        self.assertIn("rajshahi", geocode_urls[0].lower())

    def test_wear_query_with_trailing_words(self) -> None:
        service = WeatherService(
            fetch_json=_open_meteo_success_fetcher,
            cache_file=None,
        )
        result = service.handle_query("do i need to wear socks in dhaka today")
        self.assertTrue(result.ok)
        self.assertIn("wear socks", result.message.lower())


if __name__ == "__main__":
    unittest.main()
