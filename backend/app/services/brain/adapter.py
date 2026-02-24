import json
from dataclasses import dataclass
from urllib.error import URLError
from urllib.request import Request, urlopen


@dataclass
class LLMResult:
    success: bool
    text: str
    model: str
    runtime: str
    error: str | None = None


class LLMAdapter:
    def __init__(
        self,
        runtime: str,
        model: str,
        api_base: str,
        timeout_seconds: float,
        options: dict[str, object] | None = None,
        enabled: bool = True,
    ) -> None:
        self._runtime = runtime.strip().lower()
        self._model = model
        self._api_base = api_base.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._options = options or {}
        self._enabled = enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    def healthcheck(self) -> bool:
        if not self._enabled:
            return False
        if self._runtime != "ollama":
            return False
        request = Request(
            url=f"{self._api_base}/api/tags",
            method="GET",
        )
        try:
            with urlopen(request, timeout=self._timeout_seconds) as response:
                return 200 <= response.status < 300
        except URLError:
            return False
        except TimeoutError:
            return False

    def generate(
        self,
        prompt: str,
        options_override: dict[str, object] | None = None,
    ) -> LLMResult:
        if not self._enabled:
            return LLMResult(
                success=False,
                text="LLM is disabled in config.",
                model=self._model,
                runtime=self._runtime,
                error="disabled",
            )
        if self._runtime != "ollama":
            return LLMResult(
                success=False,
                text=f"Unsupported runtime: {self._runtime}.",
                model=self._model,
                runtime=self._runtime,
                error="unsupported_runtime",
            )
        options = dict(self._options)
        if options_override:
            options.update(options_override)
        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        request = Request(
            url=f"{self._api_base}/api/generate",
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self._timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except URLError:
            return LLMResult(
                success=False,
                text="LLM runtime is unreachable. Ensure Ollama is running.",
                model=self._model,
                runtime=self._runtime,
                error="unreachable",
            )
        except TimeoutError:
            return LLMResult(
                success=False,
                text="LLM runtime timed out.",
                model=self._model,
                runtime=self._runtime,
                error="timeout",
            )

        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            return LLMResult(
                success=False,
                text="LLM returned invalid JSON.",
                model=self._model,
                runtime=self._runtime,
                error="invalid_json",
            )

        generated = body.get("response")
        if not isinstance(generated, str):
            return LLMResult(
                success=False,
                text="LLM returned an empty response.",
                model=self._model,
                runtime=self._runtime,
                error="empty_response",
            )
        return LLMResult(
            success=True,
            text=generated.strip(),
            model=self._model,
            runtime=self._runtime,
        )
