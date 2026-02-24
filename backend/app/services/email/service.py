from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import re
import smtplib
from email.message import EmailMessage
from threading import RLock


@dataclass
class EmailSettings:
    smtp_host: str = ""
    smtp_port: int = 587
    username: str = ""
    password: str = ""
    from_email: str = ""
    use_tls: bool = True
    contacts: dict[str, str] | None = None


class EmailService:
    def __init__(self, file_path: Path) -> None:
        self._file_path = Path(file_path)
        self._lock = RLock()
        self._settings = EmailSettings()
        self._load()

    def get_settings(self, include_secret: bool = False) -> dict[str, object]:
        with self._lock:
            payload = asdict(self._settings)
        payload["configured"] = self.is_configured()
        if not include_secret:
            payload["password"] = "***" if payload.get("password") else ""
        return payload

    def is_configured(self) -> bool:
        with self._lock:
            s = self._settings
            return bool(
                s.smtp_host.strip()
                and s.smtp_port > 0
                and s.username.strip()
                and s.password.strip()
            )

    def update_settings(self, payload: dict[str, object]) -> dict[str, object]:
        with self._lock:
            smtp_host = str(payload.get("smtp_host", self._settings.smtp_host)).strip()
            smtp_port_raw = payload.get("smtp_port", self._settings.smtp_port)
            try:
                smtp_port = int(smtp_port_raw)
            except (TypeError, ValueError):
                raise ValueError("smtp_port must be an integer.")
            if smtp_port <= 0 or smtp_port > 65535:
                raise ValueError("smtp_port must be between 1 and 65535.")
            username = str(payload.get("username", self._settings.username)).strip()
            password_value = payload.get("password", self._settings.password)
            password = str(password_value).strip()
            from_email = str(payload.get("from_email", self._settings.from_email)).strip()
            use_tls = bool(payload.get("use_tls", self._settings.use_tls))

            self._settings = EmailSettings(
                smtp_host=smtp_host,
                smtp_port=smtp_port,
                username=username,
                password=password,
                from_email=from_email,
                use_tls=use_tls,
                contacts=dict(self._settings.contacts or {}),
            )
            self._save_locked()
        return self.get_settings(include_secret=False)

    @staticmethod
    def _normalize_contact_name(name: str) -> str:
        normalized = " ".join((name or "").lower().split())
        if normalized.startswith("my "):
            normalized = normalized[3:].strip()
        return normalized

    @staticmethod
    def _looks_like_email(value: str) -> bool:
        candidate = " ".join((value or "").split()).strip(" ,.")
        if not candidate:
            return False
        return bool(re.match(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$", candidate))

    def list_contacts(self) -> list[dict[str, str]]:
        with self._lock:
            contacts = dict(self._settings.contacts or {})
        return [
            {"name": name, "email": contacts[name]}
            for name in sorted(contacts.keys())
        ]

    def upsert_contact(self, name: str, email: str) -> dict[str, str]:
        contact_name = self._normalize_contact_name(name)
        contact_email = " ".join((email or "").split()).strip(" ,.")
        if not contact_name:
            raise ValueError("Contact name is required.")
        if not self._looks_like_email(contact_email):
            raise ValueError("A valid email is required.")
        with self._lock:
            contacts = dict(self._settings.contacts or {})
            contacts[contact_name] = contact_email
            self._settings.contacts = contacts
            self._save_locked()
        return {"name": contact_name, "email": contact_email}

    def remove_contact(self, name: str) -> bool:
        contact_name = self._normalize_contact_name(name)
        if not contact_name:
            return False
        with self._lock:
            contacts = dict(self._settings.contacts or {})
            existed = contact_name in contacts
            if existed:
                contacts.pop(contact_name, None)
                self._settings.contacts = contacts
                self._save_locked()
            return existed

    def resolve_contact(self, selector: str) -> tuple[str | None, str | None]:
        candidate = " ".join((selector or "").split()).strip(" ,.")
        if not candidate:
            return None, None
        if self._looks_like_email(candidate):
            return None, candidate
        contact_name = self._normalize_contact_name(candidate)
        with self._lock:
            contacts = dict(self._settings.contacts or {})
            email = contacts.get(contact_name)
        if not email:
            return contact_name, None
        return contact_name, email

    def send_email(self, to_email: str, subject: str, body: str) -> tuple[bool, str]:
        recipient = " ".join((to_email or "").split()).strip()
        mail_subject = str(subject or "").strip()
        mail_body = str(body or "").strip()
        if not recipient:
            return False, "Recipient email is required."
        if not mail_subject:
            return False, "Email subject is required."
        if not mail_body:
            return False, "Email body is required."

        with self._lock:
            settings = self._settings

        if not (
            settings.smtp_host.strip()
            and settings.smtp_port > 0
            and settings.username.strip()
            and settings.password.strip()
        ):
            return False, "Email is not configured. Save SMTP settings first."

        from_email = settings.from_email.strip() or settings.username.strip()
        message = EmailMessage()
        message["From"] = from_email
        message["To"] = recipient
        message["Subject"] = mail_subject
        message.set_content(mail_body)

        try:
            with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20) as client:
                client.ehlo()
                if settings.use_tls:
                    client.starttls()
                    client.ehlo()
                client.login(settings.username, settings.password)
                client.send_message(message)
        except Exception as exc:
            return False, f"Email send failed: {exc}"
        return True, f"Email sent to {recipient}."

    def _load(self) -> None:
        with self._lock:
            self._settings = EmailSettings()
            if not self._file_path.exists():
                return
            try:
                raw = json.loads(self._file_path.read_text(encoding="utf-8"))
            except Exception:
                return
            if not isinstance(raw, dict):
                return
            try:
                smtp_port = int(raw.get("smtp_port", 587))
            except (TypeError, ValueError):
                smtp_port = 587
            self._settings = EmailSettings(
                smtp_host=str(raw.get("smtp_host", "")).strip(),
                smtp_port=max(1, min(65535, smtp_port)),
                username=str(raw.get("username", "")).strip(),
                password=str(raw.get("password", "")).strip(),
                from_email=str(raw.get("from_email", "")).strip(),
                use_tls=bool(raw.get("use_tls", True)),
                contacts={
                    self._normalize_contact_name(str(key)): " ".join(str(value).split()).strip(" ,.")
                    for key, value in (raw.get("contacts", {}) or {}).items()
                    if self._normalize_contact_name(str(key))
                    and self._looks_like_email(str(value))
                },
            )

    def _save_locked(self) -> None:
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        self._file_path.write_text(
            json.dumps(asdict(self._settings), ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
