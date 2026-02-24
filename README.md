# Danny - Local Virtual Assistant Blueprint

## Vision
Deliver a premium-feeling, fully offline assistant named *Danny* that listens for the wake word, answers questions through a local LLM, opens apps and sites, and performs gesture-driven system controls while running as a background desktop companion. The UI is written with a modern framework (Tauri or WinUI 3) so it looks intentional and polished, and speech output uses natural TTS (Piper or similar) that responds as quickly as top-tier voice assistants.

## Architecture Overview
```
                  +----------------------+             +-------------------------+
                  |   Audio + Camera     |             |   System Controls        |
                  |  devices (mic, cam)  |             | (pyautogui, pycaw, OS)   |
                  +----------+-----------+             +------------+------------+
                             |                                   ^
                 Wake-word   |                        Gesture    |
                 detection   v   +-----------------------+   or    |
                            +----| Voice Pipeline (STT) |--------+ |
                            |    +-----------------------+          |
                            v                |                      |
+-----------------+     +-----------+        v             +--------+--------+
| Premium UI (IPC)|<--->| Intent    |------> Rule-based +--> | Local LLM / RAG |-->
|  status, toggles|     | Router    |        actions        |  (GPT-oss, etc.)|   Answers
+-----------------+     +-----------+                         +-----------------+
                              |                                      |
                              |                                      v
                       Open apps and sites,                   Audio output
                       searches, and local                    (Edge TTS)
                       data fetch
```

**Wake and Speech stack**: openWakeWord or a similar lightweight detector listens for "Danny" with automatic gain adjustment, hands audio to faster-whisper for transcription, then feeds the text to Edge TTS for prompt responses.

**Intent routing**: The router matches text to built-in commands (open browser, search Google or YouTube, toggle gesture). If no rule matches, it forwards the prompt to a local LLM server running GPT-oss, LLaMA-3 GGML, or any other open-weight model configured under models/. This keeps everything offline and zero cost.

**Gesture layer**: OpenCV plus MediaPipe Hands scan the camera when gesture mode is active. Circular motions of the index and middle fingers adjust volume, vertical shifts scroll, and index tracking moves the cursor. The gesture thread runs independently and can be enabled or disabled by voice.

**UI**: Tauri or WinUI 3 renders a premium dashboard that shows listening state, gesture status, audio levels, and command history. IPC passes commands and events between the front end and the Python backend so animations (status chips, gradients, fonts) stay smooth.

## Modules to Implement
1. wake/ - microphone driver, wake word detection, duplex audio queue.
2. speech/ - STT via faster-whisper, caching, noise suppression heuristics.
3. intent/ - rule table, fallback to LLM, config file for verbs ("open", "search", "gesture").
4. actions/ - wrappers around webbrowser, subprocess, pyautogui, pycaw for OS-level tasks.
5. gesture/ - camera capture, MediaPipe pipeline, gestures mapped to volume, scroll, and mouse.
6. brain/ - local LLM server (GGML weights), prompt templates, optional vector store for RAG.
7. ui/ - premium interface, status toggles, settings (model selection, voice, privacy controls).
8. pkg/ - PyInstaller or briefcase scripts, helper utilities for packaging and GitHub releases.

## Natural Voice and Response
- TTS: use Edge TTS neural voices for expressive speech and cache phrases so replies feel as fast as possible.
- Feedback: display a visual pulse plus short chime when Danny wakes and respond with speech immediately after intent resolution.
- Caching: share pre-generated audio for frequent responses ("How may I help you?") to keep latency low.

## Gesture Control Flow
- Say Danny turn on gesture control to start the camera thread, which reads landmarks for knob, scroll, and pointer motions.
- Say Danny turn off gesture control or flip the UI toggle to pause the camera while leaving the assistant listening through the microphone.
- Runtime behavior in current backend:
  - one-hand index finger controls mouse pointer
  - one-hand vertical motion controls volume (up hand = volume up, down hand = volume down)
  - one-hand pinch holds left mouse button for drag and releases on unpinch
  - two-hand joined mode (hands together) controls only volume by moving left/right
- Check gesture health in `GET /status`:
  - `gesture_runtime_ready`
  - `gesture_last_action`
  - `gesture_last_error`

## LLM Choices and Model Management
- Start with GPT-oss 20B in GGML format or an equivalent open-weight release. Store weights under models/ and expose them through a tiny Flask or FastAPI server the UI can call.
- Allow the settings UI to pick different GGML files or directories and include a helper script to download recommended weights automatically.
- Optionally add a local vector store (FAISS, sqlite, or similar) to attach domain documents for retrieval-augmented answers without the cloud.

## Installation Preview
1. Clone the repository.
2. Install backend dependencies with `pip install -r requirements.txt`.
3. Install Playwright browser runtime once with `python -m playwright install chromium`.
4. Run `python scripts/init_config.py` to generate `config/settings.json` and model folders.
5. Edit `config/settings.json` with your local model and voice paths.
6. Launch backend with `python -m uvicorn main:app --app-dir backend --reload`.
7. Use `GET /config` to confirm model path resolution and existence checks.
8. Start the web UI with `python scripts/run_ui.py`.
9. Open `http://127.0.0.1:5500` in your browser.

Note:
- TTS is Edge-only in the current runtime. Set `tts_backend` to `edge_tts` and choose `edge_tts_voice` (default `en-US-GuyNeural`).

## Premium UI Shell (Current Step)
- UI now has a premium chat layout with:
  - left history sidebar
  - create/close chat tabs
  - text + mic chat in one place
  - settings gear panel for runtime, shortcuts, memory, and mic/camera status
  - topbar Mood button for one-click facial emotion check (`POST /emotion/check`)
- Keyboard chat does not auto-speak responses.
- Mic chat can auto-speak responses through Danny TTS.
- Use Settings to map spoken app names to executable paths; then say `danny open <name>`.
- Backend endpoint for shortcuts: `GET/PUT/DELETE /settings/apps`.
- Toggle simulation/live mode from UI or API: `GET/PUT /settings/actions`.
- FastAPI enables CORS for local UI dev origins (`127.0.0.1:5500`, `localhost:5500`, `127.0.0.1:3000`, `localhost:3000`, and `null` for file-origin testing).

### One-Command App Launcher (New)
- Start backend + voice daemon + UI together:
  - `python scripts/run_danny_app.py`
- Desktop window mode is default and uses `pywebview`.
- Install once:
  - `pip install pywebview`
- Useful flags:
  - `--no-voice` (start backend + UI only)
  - `--backend-port 8010 --ui-port 5510`
  - `--backend-stt` (voice daemon sends audio to backend STT)
  - `--no-desktop` (open in browser instead of desktop window)
  - `--no-browser` (in browser mode, do not auto-open UI)

## Voice Commands Added
- `danny increase volume` / `danny decrease volume`
- `danny increase the volume a little bit` (smaller step size)
- `danny set volume to 50 percent`
- `danny make the volume 40`
- `danny mute` / `danny unmute`
- `danny play i love you on youtube`
- `danny open youtube and play somewhere only we know`
- `danny play random song on youtube`
- `danny open spotify`
- `danny open instagram`
- `danny open inbox`
- `danny scroll down` / `danny scroll up`
- `danny click on <chat name>` (for Instagram inbox rows)
- `danny play blinding lights on spotify`
- `danny play random song on spotify`
- `danny pause` / `danny pause video`
- `danny type print("hello")`
- `danny write a simple python function`
- `danny write an essay` (asks follow-up if topic/limit is missing)
- `danny sleep` / `danny wake up`
- `danny stop writing` (interrupt active typing/generation flow)
- `danny stop talking` / `danny stop` (stop TTS immediately)
- `danny continue` / `danny resume` (continue the last interrupted reply)
- `danny clear everything` (presses Control+C then Delete in the active window)
- `danny backspace` / `danny backspace 5`
- `danny undo` / `danny undo last sentence`
- `danny delete word quantum`
- `danny what's the weather in new york`
- `danny how's the weather of rajshahi`
- `danny do i need to wear socks in dhaka`
- `danny what's my mood`
- `danny am i sad`

## Weather + Emotion (Built-In)
- Weather is now first-class command handling (not dependent on skill matching).
- Weather provider order:
  - Open-Meteo (primary)
  - wttr.in (fallback)
  - in-memory + file cache (`config/weather_cache.json`) with TTL (`weather_cache_ttl_seconds`, default 600).
- STT location aliases include:
  - `rachai`, `rachahi`, `rajsahi`, `rajshai` -> `rajshahi`
- Emotion check is on-demand facial inference using:
  - `Emotion detector ai/facialemotionmodel.json`
  - `Emotion detector ai/facialemotionmodel.h5`
- Mood command temporarily pauses gesture camera access, runs inference, then restores gesture mode.
- New `/status` fields:
  - `emotion_runtime_ready`
  - `emotion_last_label`
  - `emotion_last_confidence`
  - `emotion_last_error`
  - `emotion_checked_at_utc`

Dependency note:
- Install voice/runtime dependencies in your venv:
  - `pip install -r requirements.voice.txt`

## Pro Feature Pack (New)
- `danny add task finish math homework`
- `danny list tasks`
- `danny complete task 1` / `danny remove task 1`
- `danny clear completed tasks`

- `danny send email to someone@gmail.com subject Hello body How are you`
- Configure SMTP in UI Settings -> Email Automation or API `PUT /email/settings`.

- `danny remind me to pray in 30 minutes`
- `danny remind me to submit assignment at 6:30 pm`
- `danny list reminders`
- `danny cancel next reminder` / `danny cancel reminder 1`

- `danny set reply style to short|balanced|detailed|auto`
- Adaptive mode (`auto`) changes response length based on prompt type.

- `danny correct benny to danny`
- `danny remove correction benny`
- `danny list corrections`

- `danny minimize window`
- `danny maximize window`
- `danny restore window`
- `danny snap window left` / `danny snap window right`
- `danny switch window`
- `danny close window`

- `danny help with this screen`
  - Uses active window title + clipboard text as context.
  - Best flow: copy relevant on-screen text first, then ask for help.

## Instagram Web Control (New)
- Danny now supports browser automation for Instagram inbox workflows using Playwright.
- Commands:
  - `danny open instagram`
  - `danny open inbox`
  - `danny scroll down` / `danny scroll up`
  - `danny click on fariha`
  - `danny type hello`
  - `danny send`
- First run behavior:
  - Chromium opens with a persistent profile under `config/playwright-profile`.
  - Log in to Instagram once in that browser profile.
  - Future commands reuse the same profile/session.
- If Playwright is missing, install with:
  - `pip install -r requirements.txt`
  - `python -m playwright install chromium`

## AI Writing To Cursor (New)
- `write ...` now means: generate content with LLM, then type it at your active cursor.
- `type ...` remains literal typing of exactly what you said.
- STT tolerance: if microphone hears `right ...` instead of `write ...`, Danny treats it as writing intent when writing keywords are present.
- Essay flow:
  - Say: `danny write an essay`
  - Danny asks: topic + word limit
  - You answer: `quantum mechanics under 50 words`
  - Danny generates and types it in your focused editor.
- Code flow:
  - Say: `danny write a simple python code for fibonacci`
  - Danny generates code and types it directly.

Important:
- Cursor focus controls where text goes. Keep Notepad/VS Code focused before issuing `write`.
- If typing fails (permissions/focus), Danny reports a non-crashing error message.
- While in sleep mode, non-wake speech is ignored until you say `danny`.
- For exact volume set/mute on Windows, install main dependencies including `pycaw` and `comtypes` (`pip install -r requirements.txt`).
- For broad song names (for example `play i love you on youtube`), Danny may ask for choice `1/2/3` and then play the selected result.

Note: if `actions_dry_run` is `true`, Danny will simulate actions without controlling your PC. Set it to `false` in `config/settings.json` for real execution.

Runtime toggle (no restart needed):
- `GET /settings/actions`
- `PUT /settings/actions` with `{"dry_run": false}` for live control, or `{"dry_run": true}` for safe simulation.

Dangerous action confirmation (live mode):
- In live mode (`dry_run=false`), Danny asks confirmation before `open`, `type`, `delete`, `backspace`, and `undo`.
- Say `yes` to execute, `no` to cancel.

## Personal Memory (New)
- Persistent local memory is stored in `config/memory.db` (SQLite).
- Memory runs fully offline and survives restart.
- Voice commands:
  - `danny remember that my name is Eusha`
  - `danny what do you remember about me`
  - `danny what is my education`
  - `danny forget my name`
  - `danny forget everything`
- UI memory import:
  - Paste a profile paragraph in the **Personal Memory** section and click **Import Memory**.
  - Backend endpoints: `GET /settings/memory`, `POST /settings/memory/import`.

### What Danny Should Remember
- `name` (your preferred name)
- `education` (what you study or your degree)
- `occupation` (job/role)
- `current_project` (what you are building/working on)
- `future_goal` (your long-term goal)
- `location` (city/country if you share it)
- `friends` (friend names you mention)
- `favorite_songs`
- `apps_used` (apps you mention or open)
- `phone_number`
- `email`

## Wake Session Mode (New)
- If you say only `danny`, assistant responds with `How can I help you <name>?`
- After wake, you can continue speaking without repeating `danny` for a short window.
- Session timeout is controlled by `conversation_session_seconds` in config.

## Live Microphone Loop (New)
- Script: `scripts/voice_daemon.py`
- Runs always-on local listening from your microphone (offline STT).
- Sends recognized speech to `/voice/process` continuously.

Setup:
1. Install optional voice dependencies:
   - `pip install -r requirements.voice.txt`
   - Includes `faster-whisper` (STT), `openwakeword` (audio wake word), `opencv-python`, and `mediapipe` (gesture tracking).
2. Recommended (free + better accuracy on CPU): use faster-whisper:
   - `python scripts/voice_daemon.py --engine faster-whisper --fw-model base.en --fw-compute-type int8 --speak-replies`
3. Optional backend STT mode (send raw audio to backend for transcription):
   - `python scripts/voice_daemon.py --engine faster-whisper --backend-stt --speak-replies`
   - Backend uses `SpeechToTextService` (faster-whisper) for `/voice/process`.
   - Set `DANNY_STT_MODEL` (example: `base.en` or `small.en`) to choose backend model.
4. Optional real audio wake model (`openwakeword`):
   - Place your wake model at: `models/wake/danny.onnx`
   - Backend will use audio wake detection automatically when this file exists.
   - If you want to allow built-in openWakeWord models without a custom file, set:
   - `set DANNY_WAKE_ALLOW_DEFAULT_MODELS=1` (Windows)
   - Optional model key override:
   - `set DANNY_WAKE_MODEL_KEY=<model_name>`
5. Optional Vosk mode (fallback):
   - Download a Vosk model (example: `vosk-model-small-en-us-0.15`) and extract it under:
   - `models/stt/vosk-model-small-en-us-0.15`
   - Run with:
   - `python scripts/voice_daemon.py --engine vosk --model-dir "models/stt/vosk-model-small-en-us-0.15" --speak-replies`

Tips:
- Say `danny` alone to enter session mode.
- Then continue speaking commands without repeating wake word.
- Press `Ctrl+C` to stop the daemon.
- `--early-wake` is optional and off by default. Enable it only if wake feels slow; it can cause repeated wake triggers on noisy audio.
- For better accuracy, prefer a larger Vosk model than `small` when your PC can handle it.
- Use `python scripts/voice_daemon.py --list-devices` and choose the correct microphone if recognition quality is poor.
- For your hardware (Ryzen 7 5700G, 16GB RAM): start with `--engine faster-whisper --fw-model base.en --fw-compute-type int8`.
- If you want more accuracy and can accept more latency, try `--fw-model small.en`.
- In backend STT mode, use `set DANNY_STT_MODEL=small.en` (Windows) before starting backend.
- For lower latency, use: `--fw-beam-size 1 --fw-min-silence-ms 350`.
- Add your own names/terms in `config/stt_phrases.txt` (for example `eusha`, project names, app names).
- Auto-calibration is built in for faster-whisper (`--fw-calibrate-seconds 2.0` by default). Stay silent for those first seconds.
- If room noise is high, increase `--fw-start-multiplier` to `3.5` and `--fw-end-multiplier` to `2.3`.

### Mic Tuner (New)
- Use the tuner to get room/mic-specific thresholds:
  - `python scripts/mic_tuner.py --ambient-seconds 3 --speech-seconds 8`
- It saves a profile to `config/stt_profile.json` and prints a ready-to-run `voice_daemon.py` command.
- `voice_daemon.py` auto-loads `config/stt_profile.json` by default when values are still at defaults.
- Disable profile loading with `--no-stt-profile` or use another file with `--stt-profile "<path>"`.
- If you have multiple microphones, list devices first:
  - `python scripts/mic_tuner.py --list-devices`

Config flags:
- `memory_enabled`: master switch
- `memory_auto_capture`: auto-save personal facts from normal conversation
- `memory_db_path`: SQLite file path
- `conversation_session_seconds`: no-wake follow-up window after wake word

## Voice Pipeline
- Use `POST /voice/process` with `{"utterance":"danny open youtube"}` to test wake word + STT flow.
- Use `POST /gesture/process` with `{"motion":"scroll"}` after saying `Danny turn on gesture control` to exercise the gesture stub.
- `SpeechToTextService` supports faster-whisper backend STT from PCM16 payloads.
- `WakeWordService` supports openWakeWord audio wake detection when configured, with text wake fallback.

## New API Endpoints
- Skills (Self-Evolution V1):
  - `POST /skills/generate` with `{"name":"...","description":"..."}`
  - `GET /skills/pending/{skill_id}`
  - `POST /skills/install` with `{"skill_id":"...","confirmed":true}`
  - `GET /skills`
  - `DELETE /skills/{skill_name}`
  - `POST /skills/reload`

- To-do:
  - `GET /todos?include_done=true`
  - `POST /todos` with `{"text":"..."}` 
  - `POST /todos/complete` with `{"selector":"1|task_id|text"}`
  - `POST /todos/remove` with `{"selector":"1|task_id|text"}`
  - `POST /todos/clear-completed`
  - `POST /todos/clear-all`

- Reminders:
  - `GET /reminders?include_done=false`
  - `POST /reminders` with `{"message":"...","when":"10 minutes|6:30 pm"}`
  - `POST /reminders/cancel-next`
  - `DELETE /reminders/{reminder_id}`

- Preferences:
  - `GET /preferences`
  - `PUT /preferences/reply-style` with `{"style":"auto|short|balanced|detailed"}`
  - `POST /preferences/corrections` with `{"wrong":"...","right":"..."}`
  - `POST /preferences/corrections/remove` with `{"wrong":"..."}`

- Email:
  - `GET /email/settings`
  - `PUT /email/settings`
  - `POST /email/send` with `{"to_email":"...","subject":"...","body":"..."}`

- Emotion:
  - `POST /emotion/check`

## Self-Evolution V1 (Sandboxed Skills)
- Voice commands:
  - `danny create skill weather_jacket that checks weather and tells me if I need a jacket`
  - `danny install skill weather_jacket` (Danny asks yes/no before install)
  - `danny list skills`
  - `danny remove skill weather_jacket`
  - `danny reload skills`
- Workflow:
  - Generate -> verify (AST policy + runtime load check) -> preview -> explicit install.
  - Generated code is stored under `backend/app/skills/pending/`.
  - Installed code is stored under `backend/app/skills/installed/`.
  - Registry state is stored in `config/skills_registry.json`.
- Safety policy:
  - Allowed imports: `json`, `re`, `math`, `datetime`, `typing`, `urllib`.
  - Blocked imports: `os`, `sys`, `subprocess`, `pathlib`, `shutil`, `socket`, `ctypes`, `importlib`, `threading`, `multiprocessing`.
  - Blocked calls: `eval`, `exec`, `compile`, `open`, `__import__`, `input`.

Demo transcript:
1. `danny create skill weather_jacket that checks weather in a city and recommends jacket`
2. Danny: `Pending skill 'weather_jacket' generated ... Verification passed. Say install skill weather_jacket to proceed.`
3. `danny install skill weather_jacket`
4. Danny: `Ready to install skill weather_jacket. Say yes to confirm or no to cancel.`
5. `yes`
6. Danny: `Installed skill weather_jacket.`
7. `danny do i need a jacket in dhaka`
8. Danny: `Location ..., Temperature ..., Jacket recommendation ..., Reason ...`

## Barge-In (Interrupt TTS)
- `POST /tts/speak` starts speaking through Edge TTS.
- While TTS is speaking, any `POST /voice/process` will stop TTS first when `barge_in_enabled` is true.
- In live mic mode (`scripts/voice_daemon.py`), TTS is also stopped as soon as new speech is detected (before final transcript), so interruption feels immediate.
- After interruption, you can say `continue` to resume from the last reply position.

## Edge TTS (Most Natural, Internet Required)
1. Install dependency:
   - `pip install -r requirements.txt`
2. Set in `config/settings.json`:
   - `"tts_backend": "edge_tts"`
   - `"edge_tts_voice": "en-US-GuyNeural"` (male) or another neural voice name
3. Restart backend and test:
   - `curl.exe --noproxy \"*\" -X POST \"http://127.0.0.1:8000/tts/speak\" -H \"Content-Type: application/json\" -d \"{\\\"text\\\":\\\"Hello Eusha. How can I help you?\\\"}\"`

Note:
- This uses Microsoft’s service via the `edge-tts` library. It usually works without an API key but it is not an official “free forever” API, so it may rate-limit or change.

## LLM Fallback
- Unknown commands route to the local LLM adapter (Ollama runtime by default).
- Start Ollama and ensure your configured model is available before testing fallback responses.
- Test with `POST /command` using text like `{"text":"danny explain black holes"}`.

## Production Guidance
- Package everything into a single installer with PyInstaller or Tauri plus cargo-bundle so the user runs one executable.
- Host builds on GitHub Releases and clearly note that Windows will warn about unsigned executables until you have a code signing certificate.
- Document privacy controls (mic/camera toggles), resource usage (CPU/GPU), and how to disable or mute the assistant.

## Contribution and Governance
- CONTRIBUTING.md will cover coding standards, how to add a new command, and naming conventions for gestures.
- Use GitHub issues for feature requests and tag helper threads with help wanted for community contributions.
- License the project under MIT so anyone can remix it freely.

*Diagram note: ASCII component flow here; update when the UI/IPC contracts stabilize.*
