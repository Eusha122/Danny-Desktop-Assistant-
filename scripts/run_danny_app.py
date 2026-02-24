from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
import webbrowser


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start Danny as one app bundle (backend + voice + UI)."
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to use for child processes.",
    )
    parser.add_argument("--backend-host", default="127.0.0.1")
    parser.add_argument("--backend-port", type=int, default=8010)
    parser.add_argument("--ui-host", default="127.0.0.1")
    parser.add_argument("--ui-port", type=int, default=5510)
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Start backend+UI only (skip voice daemon).",
    )
    parser.add_argument(
        "--voice-engine",
        choices=("faster-whisper", "vosk"),
        default="faster-whisper",
    )
    parser.add_argument("--fw-model", default="base.en")
    parser.add_argument("--fw-compute-type", default="int8")
    parser.add_argument(
        "--backend-stt",
        action="store_true",
        help="Use backend STT mode for voice daemon.",
    )
    parser.add_argument(
        "--desktop",
        dest="desktop",
        action="store_true",
        help="Open Danny inside a desktop window (pywebview).",
    )
    parser.add_argument(
        "--no-desktop",
        dest="desktop",
        action="store_false",
        help="Open Danny in a normal browser tab.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not auto-open the UI URL in browser mode.",
    )
    parser.set_defaults(desktop=True)
    return parser.parse_args()


def _http_json(url: str, timeout: float = 2.0) -> dict[str, object] | None:
    request = Request(url=url, method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
    except (URLError, TimeoutError, OSError):
        return None
    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if isinstance(decoded, dict):
        return decoded
    return None


def _http_text(url: str, timeout: float = 2.0) -> str | None:
    request = Request(url=url, method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", errors="ignore")
    except (URLError, TimeoutError, OSError):
        return None


def _is_backend_healthy(api_base: str) -> bool:
    payload = _http_json(f"{api_base.rstrip('/')}/health", timeout=1.8)
    return bool(payload and payload.get("status") == "ok")


def _is_url_reachable(url: str) -> bool:
    request = Request(url=url, method="GET")
    try:
        with urlopen(request, timeout=1.8):
            return True
    except (URLError, TimeoutError, OSError):
        return False


def _is_danny_ui(ui_base: str) -> bool:
    html = _http_text(f"{ui_base.rstrip('/')}/index.html", timeout=1.8)
    if not html:
        return False
    return "Danny Assistant" in html and "id=\"newChatBtn\"" in html


def _resolve_ui_port(host: str, preferred_port: int) -> tuple[int, bool]:
    preferred_base = f"http://{host}:{preferred_port}"

    if _is_danny_ui(preferred_base):
        return preferred_port, True

    if not _is_url_reachable(preferred_base):
        return preferred_port, False

    for port in range(preferred_port + 1, preferred_port + 31):
        candidate_base = f"http://{host}:{port}"
        if _is_danny_ui(candidate_base):
            return port, True
        if not _is_url_reachable(candidate_base):
            print(
                f"[warn] Port {preferred_port} is busy with another server. "
                f"Using UI port {port} for Danny."
            )
            return port, False

    raise RuntimeError(
        "Could not find a free UI port near the requested port. "
        "Close other local servers and try again."
    )


def _spawn(name: str, command: list[str], cwd: Path, env: dict[str, str]) -> subprocess.Popen[str]:
    print(f"[start] {name}: {' '.join(command)}")
    return subprocess.Popen(  # noqa: S603
        command,
        cwd=str(cwd),
        env=env,
        text=True,
    )


def _wait_for_backend(
    api_base: str,
    process: subprocess.Popen[str],
    timeout_s: float = 45.0,
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _is_backend_healthy(api_base):
            return
        if process.poll() is not None:
            raise RuntimeError(
                f"Backend exited early with code {process.returncode}."
            )
        time.sleep(0.6)
    raise RuntimeError("Backend did not become healthy in time.")


def _wait_for_danny_ui(
    ui_base: str,
    process: subprocess.Popen[str],
    timeout_s: float = 20.0,
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _is_danny_ui(ui_base):
            return
        if process.poll() is not None:
            raise RuntimeError(f"UI process exited early with code {process.returncode}.")
        time.sleep(0.5)
    raise RuntimeError(f"Danny UI did not become reachable in time: {ui_base}/index.html")


def _run_desktop_window(ui_url: str) -> bool:
    try:
        import webview  # type: ignore
    except Exception:  # pragma: no cover
        print(
            "[warn] Desktop mode requires pywebview. "
            "Install with: pip install pywebview"
        )
        return False

    print(f"[ok] Opening desktop window: {ui_url}")
    webview.create_window(
        title="Danny Assistant",
        url=ui_url,
        width=1440,
        height=920,
        min_size=(1000, 700),
    )
    webview.start()
    return True


def _shutdown(processes: list[tuple[str, subprocess.Popen[str]]]) -> None:
    for name, process in reversed(processes):
        if process.poll() is not None:
            continue
        print(f"[stop] {name}")
        process.terminate()
        try:
            process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            process.kill()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    api_base = f"http://{args.backend_host}:{args.backend_port}"

    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    for key in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "all_proxy",
    ):
        env.pop(key, None)

    started: list[tuple[str, subprocess.Popen[str]]] = []
    try:
        if _is_backend_healthy(api_base):
            print(f"[ok] Backend already running at {api_base}")
        else:
            backend_cmd = [
                args.python,
                "-m",
                "uvicorn",
                "main:app",
                "--app-dir",
                "backend",
                "--host",
                args.backend_host,
                "--port",
                str(args.backend_port),
            ]
            backend_proc = _spawn("backend", backend_cmd, root, env)
            started.append(("backend", backend_proc))
            _wait_for_backend(api_base, backend_proc)
            print(f"[ok] Backend healthy at {api_base}")

        ui_port, ui_already_running = _resolve_ui_port(args.ui_host, args.ui_port)
        ui_base = f"http://{args.ui_host}:{ui_port}"
        ui_url = f"{ui_base}/index.html"

        if ui_already_running:
            print(f"[ok] Danny UI already running at {ui_base}")
        else:
            ui_cmd = [
                args.python,
                "scripts/run_ui.py",
                "--host",
                args.ui_host,
                "--port",
                str(ui_port),
            ]
            ui_proc = _spawn("ui", ui_cmd, root, env)
            started.append(("ui", ui_proc))
            _wait_for_danny_ui(ui_base, ui_proc)
            print(f"[ok] Danny UI ready at {ui_base}")

        if not args.no_voice:
            voice_cmd = [
                args.python,
                "scripts/voice_daemon.py",
                "--api-base",
                api_base,
                "--engine",
                args.voice_engine,
                "--speak-replies",
            ]
            if args.voice_engine == "faster-whisper":
                voice_cmd.extend(
                    [
                        "--fw-model",
                        args.fw_model,
                        "--fw-compute-type",
                        args.fw_compute_type,
                        "--fw-beam-size",
                        "1",
                    ]
                )
            if args.backend_stt:
                voice_cmd.append("--backend-stt")
            voice_proc = _spawn("voice", voice_cmd, root, env)
            started.append(("voice", voice_proc))

        print("")
        print("Danny app is running.")
        print(f"UI: {ui_url}")
        print(f"API: {api_base}")

        if args.desktop:
            opened_desktop = _run_desktop_window(ui_url)
            if opened_desktop:
                print("Desktop window closed.")
                return
            print("[warn] Falling back to browser mode.")

        if not args.no_browser:
            webbrowser.open(ui_url)

        print("Press Ctrl+C to stop everything started by this launcher.")
        while True:
            for name, process in list(started):
                if process.poll() is not None:
                    if name == "voice":
                        print(
                            f"[warn] voice exited with code {process.returncode}. "
                            "Backend/UI will keep running."
                        )
                        started = [item for item in started if item[1] is not process]
                        continue
                    raise RuntimeError(
                        f"{name} exited with code {process.returncode}."
                    )
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nInterrupted. Shutting down...")
    finally:
        _shutdown(started)


if __name__ == "__main__":
    main()
