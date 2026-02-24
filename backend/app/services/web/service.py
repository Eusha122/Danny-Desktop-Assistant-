from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock


@dataclass
class WebAutomationResult:
    success: bool
    message: str


class WebAutomationService:
    def __init__(self, profile_dir: Path, dry_run: bool = True) -> None:
        self._profile_dir = Path(profile_dir)
        self._dry_run = dry_run
        self._lock = RLock()
        self._playwright = None
        self._context = None
        self._page = None

    def set_dry_run(self, enabled: bool) -> None:
        with self._lock:
            self._dry_run = bool(enabled)

    def open_instagram(self) -> WebAutomationResult:
        return self._open_url("https://www.instagram.com/")

    def open_instagram_inbox(self) -> WebAutomationResult:
        return self._open_url("https://www.instagram.com/direct/inbox/")

    def scroll_inbox(self, direction: str, steps: int = 1) -> WebAutomationResult:
        if direction not in {"up", "down"}:
            return WebAutomationResult(False, "Invalid scroll direction.")
        steps = max(1, min(8, int(steps)))
        if self._dry_run:
            return WebAutomationResult(
                True,
                f"Dry run: would scroll {direction} in Instagram inbox by {steps} step(s).",
            )
        ready = self._ensure_instagram_page()
        if not ready.success:
            return ready
        delta = 340 * steps
        if direction == "up":
            delta *= -1
        try:
            moved = bool(
                self._page.evaluate(
                    """
                    (scrollDelta) => {
                      const all = Array.from(document.querySelectorAll("*"));
                      const candidates = all.filter((el) => {
                        if (!(el instanceof HTMLElement)) return false;
                        const rect = el.getBoundingClientRect();
                        if (rect.width < 180 || rect.height < 220) return false;
                        if (rect.left > window.innerWidth * 0.65) return false;
                        if (el.scrollHeight <= el.clientHeight + 40) return false;
                        return true;
                      });
                      candidates.sort((a, b) => {
                        const areaA = a.clientWidth * a.clientHeight;
                        const areaB = b.clientWidth * b.clientHeight;
                        return areaB - areaA;
                      });
                      const target = candidates[0] || document.scrollingElement || document.body;
                      const before = target.scrollTop || 0;
                      target.scrollBy(0, scrollDelta);
                      const after = target.scrollTop || 0;
                      return Math.abs(after - before) > 0;
                    }
                    """,
                    delta,
                )
            )
        except Exception as exc:
            return WebAutomationResult(False, f"Scroll failed: {exc}")
        if moved:
            return WebAutomationResult(True, f"Scrolled {direction}.")
        return WebAutomationResult(
            False,
            "Could not scroll inbox list. Make sure Instagram inbox is open.",
        )

    def click_chat(self, name: str) -> WebAutomationResult:
        target = " ".join((name or "").split()).strip()
        if not target:
            return WebAutomationResult(False, "Tell me which chat name to click.")
        if self._dry_run:
            return WebAutomationResult(True, f"Dry run: would click chat '{target}'.")
        ready = self._ensure_instagram_page()
        if not ready.success:
            return ready
        try:
            escaped = re.escape(target)
            locator = self._page.locator(f"text=/{escaped}/i").first
            if locator.count() == 0:
                return WebAutomationResult(False, f"Could not find chat '{target}'.")
            locator.scroll_into_view_if_needed(timeout=2500)
            locator.click(timeout=3500)
        except Exception as exc:
            return WebAutomationResult(False, f"Click failed for '{target}': {exc}")
        return WebAutomationResult(True, f"Opened chat '{target}'.")

    def type_message(self, text: str) -> WebAutomationResult:
        message = (text or "").strip()
        if not message:
            return WebAutomationResult(False, "Tell me what to type.")
        if self._dry_run:
            return WebAutomationResult(True, f"Dry run: would type message: {message}")
        ready = self._ensure_instagram_page()
        if not ready.success:
            return ready
        try:
            if self._try_fill_textarea(message):
                return WebAutomationResult(True, "Typed message.")
            if self._try_fill_contenteditable(message):
                return WebAutomationResult(True, "Typed message.")
        except Exception as exc:
            return WebAutomationResult(False, f"Typing failed: {exc}")
        return WebAutomationResult(False, "Could not find message input box.")

    def send_message(self) -> WebAutomationResult:
        if self._dry_run:
            return WebAutomationResult(True, "Dry run: would send message.")
        ready = self._ensure_instagram_page()
        if not ready.success:
            return ready
        try:
            send_button = self._page.get_by_role("button", name=re.compile("^send$", re.I)).first
            if send_button.count() > 0:
                send_button.click(timeout=2000)
                return WebAutomationResult(True, "Sent message.")
            if self._focus_message_input():
                self._page.keyboard.press("Enter")
                return WebAutomationResult(True, "Sent message.")
        except Exception as exc:
            return WebAutomationResult(False, f"Send failed: {exc}")
        return WebAutomationResult(False, "Could not find Send button.")

    def is_instagram_active(self) -> bool:
        with self._lock:
            page = self._page
        if page is None:
            return False
        try:
            url = str(page.url or "")
        except Exception:
            return False
        return "instagram.com" in url

    def close(self) -> None:
        with self._lock:
            context = self._context
            playwright = self._playwright
            self._context = None
            self._playwright = None
            self._page = None
        if context is not None:
            try:
                context.close()
            except Exception:
                pass
        if playwright is not None:
            try:
                playwright.stop()
            except Exception:
                pass

    def _open_url(self, url: str) -> WebAutomationResult:
        if self._dry_run:
            return WebAutomationResult(True, f"Dry run: would open {url}")
        ensure = self._ensure_browser()
        if not ensure.success:
            return ensure
        try:
            self._page.goto(url, wait_until="domcontentloaded", timeout=18000)
        except Exception as exc:
            text = str(exc).lower()
            if "target page, context or browser has been closed" in text:
                self.close()
                ensure_again = self._ensure_browser()
                if not ensure_again.success:
                    return ensure_again
                try:
                    self._page.goto(url, wait_until="domcontentloaded", timeout=18000)
                except Exception as retry_exc:
                    return WebAutomationResult(False, f"Open failed: {retry_exc}")
            else:
                return WebAutomationResult(False, f"Open failed: {exc}")
        return WebAutomationResult(True, f"Opened {url}")

    def _ensure_instagram_page(self) -> WebAutomationResult:
        ensure = self._ensure_browser()
        if not ensure.success:
            return ensure
        try:
            url = str(self._page.url or "")
        except Exception:
            url = ""
        if "instagram.com" not in url:
            return self.open_instagram_inbox()
        return WebAutomationResult(True, "Instagram page ready.")

    def _ensure_browser(self) -> WebAutomationResult:
        with self._lock:
            if self._runtime_ready():
                return WebAutomationResult(True, "Browser ready.")
            self._dispose_runtime_locked()
            try:
                from playwright.sync_api import sync_playwright
            except Exception:
                return WebAutomationResult(
                    False,
                    "Playwright is missing. Install with pip and run: python -m playwright install chromium",
                )
            try:
                self._profile_dir.mkdir(parents=True, exist_ok=True)
                self._playwright = sync_playwright().start()
                self._context = self._playwright.chromium.launch_persistent_context(
                    user_data_dir=str(self._profile_dir),
                    headless=False,
                )
                if self._context.pages:
                    self._page = self._context.pages[0]
                else:
                    self._page = self._context.new_page()
            except Exception as exc:
                self._playwright = None
                self._context = None
                self._page = None
                return WebAutomationResult(
                    False,
                    f"Could not start browser automation: {exc}",
                )
        return WebAutomationResult(True, "Browser ready.")

    def _runtime_ready(self) -> bool:
        if self._page is None or self._context is None or self._playwright is None:
            return False
        try:
            if self._page.is_closed():
                return False
            _ = self._context.pages
        except Exception:
            return False
        return True

    def _dispose_runtime_locked(self) -> None:
        context = self._context
        playwright = self._playwright
        self._context = None
        self._playwright = None
        self._page = None
        if context is not None:
            try:
                context.close()
            except Exception:
                pass
        if playwright is not None:
            try:
                playwright.stop()
            except Exception:
                pass

    def _focus_message_input(self) -> bool:
        selectors = [
            "textarea[placeholder*='Message']",
            "textarea[aria-label*='Message']",
            "div[role='textbox'][contenteditable='true']",
            "div[contenteditable='true']",
        ]
        for selector in selectors:
            try:
                loc = self._page.locator(selector).first
                if loc.count() == 0:
                    continue
                loc.click(timeout=2000)
                return True
            except Exception:
                continue
        return False

    def _try_fill_textarea(self, message: str) -> bool:
        selectors = [
            "textarea[placeholder*='Message']",
            "textarea[aria-label*='Message']",
            "textarea",
        ]
        for selector in selectors:
            loc = self._page.locator(selector).first
            if loc.count() == 0:
                continue
            try:
                loc.click(timeout=1500)
                loc.fill(message, timeout=1500)
                return True
            except Exception:
                try:
                    loc.click(timeout=1500)
                    self._page.keyboard.type(message, delay=8)
                    return True
                except Exception:
                    continue
        return False

    def _try_fill_contenteditable(self, message: str) -> bool:
        selectors = [
            "div[role='textbox'][contenteditable='true']",
            "div[contenteditable='true']",
        ]
        for selector in selectors:
            loc = self._page.locator(selector).first
            if loc.count() == 0:
                continue
            try:
                loc.click(timeout=1500)
                self._page.keyboard.type(message, delay=8)
                return True
            except Exception:
                continue
        return False
