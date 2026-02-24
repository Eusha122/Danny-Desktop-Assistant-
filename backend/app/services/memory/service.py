import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock


@dataclass(frozen=True)
class MemoryFact:
    field: str
    value: str


class MemoryService:
    _DISALLOWED_NAME_VALUES = {
        "danny",
        "assistant",
        "ai",
        "bot",
        "chatgpt",
    }
    _SINGLE_FIELDS = {
        "full_name",
        "preferred_name",
        "name",
        "gender",
        "age",
        "country",
        "education",
        "english_level",
        "occupation",
        "location",
        "current_project",
        "future_goal",
        "dream_university",
        "company_name",
        "domain",
        "chess_elo",
        "phone_number",
        "email",
    }
    _FIELD_ALIASES = {
        "full name": "full_name",
        "preferred name": "preferred_name",
        "name": "name",
        "gender": "gender",
        "sex": "gender",
        "age": "age",
        "years old": "age",
        "country": "country",
        "education": "education",
        "current education level": "education",
        "education level": "education",
        "study": "education",
        "studies": "education",
        "degree": "education",
        "english level": "english_level",
        "english proficiency": "english_level",
        "job": "occupation",
        "work": "occupation",
        "occupation": "occupation",
        "profession": "occupation",
        "location": "location",
        "city": "location",
        "project": "current_project",
        "current project": "current_project",
        "focus": "current_project",
        "goal": "future_goal",
        "long term goal": "future_goal",
        "long-term goal": "future_goal",
        "future goal": "future_goal",
        "dream": "future_goal",
        "dream university": "dream_university",
        "company name": "company_name",
        "domain": "domain",
        "chess elo": "chess_elo",
        "friend": "friends",
        "friends": "friends",
        "song": "favorite_songs",
        "songs": "favorite_songs",
        "favorite song": "favorite_songs",
        "app": "apps_used",
        "apps": "apps_used",
        "application": "apps_used",
        "phone": "phone_number",
        "phone number": "phone_number",
        "number": "phone_number",
        "email": "email",
        "mail": "email",
    }
    _FACT_ORDER = [
        "preferred_name",
        "full_name",
        "name",
        "gender",
        "age",
        "country",
        "education",
        "english_level",
        "occupation",
        "chess_elo",
        "dream_university",
        "company_name",
        "domain",
        "current_project",
        "future_goal",
        "location",
        "friends",
        "favorite_songs",
        "apps_used",
        "phone_number",
        "email",
    ]

    def __init__(
        self,
        db_path: Path,
        enabled: bool = True,
        auto_capture: bool = True,
    ) -> None:
        self._db_path = Path(db_path)
        self._enabled = enabled
        self._auto_capture = auto_capture
        self._lock = RLock()
        if self._enabled:
            self._init_db()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def db_path(self) -> Path:
        return self._db_path

    def fact_count(self) -> int:
        if not self._enabled:
            return 0
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM facts").fetchone()
        return int(row[0]) if row else 0

    def capture_explicit(self, text: str) -> list[MemoryFact]:
        if not self._enabled:
            return []
        payload = text.strip()
        if not payload:
            return []
        payload = re.sub(r"^\s*danny[, ]+", "", payload, flags=re.IGNORECASE)
        payload = re.sub(r"^\s*remember that\s+", "", payload, flags=re.IGNORECASE)
        payload = re.sub(r"^\s*remember\s+", "", payload, flags=re.IGNORECASE)
        extracted = self._extract_facts(payload)
        return self._save_facts(extracted)

    def import_paragraph(self, text: str) -> list[MemoryFact]:
        if not self._enabled:
            return []
        payload = text.strip()
        if not payload:
            return []
        extracted = self._extract_facts(payload)
        return self._save_facts(extracted)

    def auto_capture(self, text: str) -> list[MemoryFact]:
        if not self._enabled or not self._auto_capture:
            return []
        payload = text.strip()
        if not payload:
            return []
        extracted = self._extract_facts(payload)
        # Keep sensitive identity fields explicit to avoid noisy STT overwrites.
        extracted = [
            item
            for item in extracted
            if item.field not in {"name", "phone_number", "email"}
        ]
        return self._save_facts(extracted)

    def looks_like_personal_fact_statement(self, text: str) -> bool:
        lowered = text.strip().lower()
        if not lowered or lowered.endswith("?"):
            return False
        markers = (
            "my name is",
            "full name",
            "preferred name",
            "gender",
            "my age is",
            "i am called",
            "i study",
            "i work as",
            "i live in",
            "i am from",
            "my friend",
            "my friends are",
            "my favorite song",
            "my favorite songs",
            "my phone",
            "my number",
            "my email",
            "my goal",
            "future goal",
            "i am working on",
            "my project",
            "i use",
        )
        if any(marker in lowered for marker in markers):
            return True
        if re.search(r"\bi am \d{1,3} years old\b", lowered):
            return True
        if re.search(r"\bi'm \d{1,3}\b", lowered):
            return True
        return False

    def remember_open_target(self, target: str | None) -> None:
        if not self._enabled:
            return
        candidate = (target or "").strip()
        if not candidate:
            return
        if "." in candidate and " " not in candidate:
            # likely a raw URL/domain; skip.
            return
        clean = self._clean_value(candidate)
        if not clean:
            return
        self._save_facts([MemoryFact(field="apps_used", value=clean)])

    def saved_reply(self, facts: list[MemoryFact]) -> str:
        if not facts:
            return "I could not find a clear fact to remember."
        labels = [f"{self._label(f.field)}={f.value}" for f in facts[:4]]
        suffix = "" if len(facts) <= 4 else ", and more"
        return f"Saved to memory: {', '.join(labels)}{suffix}."

    def forget(self, query: str | None) -> tuple[bool, str]:
        if not self._enabled:
            return False, "Memory is disabled."
        text = (query or "").strip().lower()
        if not text or text in {"everything", "all", "all memory", "memory"}:
            with self._connect() as conn:
                conn.execute("DELETE FROM facts")
                conn.commit()
            return True, "Cleared all saved memory."

        field = self._resolve_field(text)
        if not field:
            return (
                False,
                "Tell me what to forget, for example: forget my education.",
            )

        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM facts WHERE field = ?", (field,))
            conn.commit()
            removed = cursor.rowcount > 0
        if not removed:
            return False, f"I did not have saved {self._label(field)}."
        return True, f"Forgot your {self._label(field)}."

    def recall(self, query: str | None = None) -> str:
        if not self._enabled:
            return "Memory is disabled."
        facts = self.get_all()
        if not facts:
            return "I do not have personal details saved yet."

        if query:
            field = self._resolve_field(query)
            if field:
                values = facts.get(field, [])
                if field == "name":
                    if not values:
                        values = (facts.get("preferred_name", []) or []) + (
                            facts.get("full_name", []) or []
                        )
                    values = [
                        value
                        for value in values
                        if self._looks_like_user_name(value)
                    ]
                if not values:
                    return f"I do not have your {self._label(field)} yet."
                if field in self._SINGLE_FIELDS:
                    return f"Your {self._label(field)} is {values[0]}."
                return f"Your {self._label(field)} are {', '.join(values)}."

        parts: list[str] = []
        for field in self._FACT_ORDER:
            values = facts.get(field, [])
            if not values:
                continue
            text = values[0] if field in self._SINGLE_FIELDS else ", ".join(values)
            parts.append(f"{self._label(field)}: {text}")
        if not parts:
            return "I do not have personal details saved yet."
        return "I remember " + "; ".join(parts) + "."

    def snapshot(self) -> list[tuple[str, list[str]]]:
        facts = self.get_all()
        rows: list[tuple[str, list[str]]] = []
        for field in self._FACT_ORDER:
            values = facts.get(field, [])
            if values:
                rows.append((field, values))
        for field in sorted(facts):
            if any(existing[0] == field for existing in rows):
                continue
            rows.append((field, facts[field]))
        return rows

    def get_all(self) -> dict[str, list[str]]:
        if not self._enabled:
            return {}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT field, value FROM facts ORDER BY field, updated_at DESC"
            ).fetchall()
        result: dict[str, list[str]] = {}
        for field, value in rows:
            field_name = str(field)
            field_value = str(value)
            if field_name in {"name", "full_name", "preferred_name"} and not self._looks_like_user_name(field_value):
                continue
            result.setdefault(field_name, []).append(field_value)
        return result

    def prompt_context(self, max_items: int = 14) -> str:
        facts = self.get_all()
        if not facts:
            return ""
        lines: list[str] = []
        for field in self._FACT_ORDER:
            values = facts.get(field, [])
            if not values:
                continue
            text = values[0] if field in self._SINGLE_FIELDS else ", ".join(values[:6])
            lines.append(f"- {self._label(field)}: {text}")
            if len(lines) >= max_items:
                break
        return "\n".join(lines)

    def augment_prompt(self, user_text: str) -> str:
        context = self.prompt_context()
        if not context:
            return user_text
        return (
            "You are Danny, a local voice assistant.\n"
            "Identity rules: You are Danny. The user is Eusha.\n"
            "Never claim you are Eusha.\n"
            "Do not say 'you can call me Eusha'.\n"
            "If asked about yourself, introduce as Danny, a local voice assistant.\n"
            "Do not answer with generic lines like 'I am an AI language model'.\n"
            "Do not pretend you have a physical location, weather, or local city context.\n"
            "Do not mention Dhaka, Bangladesh, or any location unless the user explicitly asks about location/profile.\n"
            "Never claim you executed an app/device action unless the system already executed it.\n"
            "Sound like a friendly human conversation partner.\n"
            "Answer the user's question directly first.\n"
            "Use natural sentences. Avoid bullet lists unless asked.\n"
            "Use saved user facts only when relevant. Do not invent facts.\n"
            "Never guess a person's gender. If gender is not explicitly known, use neutral wording.\n"
            "Keep private details concise unless the user asks for them.\n"
            f"Saved facts:\n{context}\n\n"
            f"User message:\n{user_text}"
        )

    def preferred_name(self) -> str | None:
        facts = self.get_all()
        preferred = facts.get("preferred_name", [])
        if preferred:
            candidate = preferred[0].strip()
            if self._looks_like_user_name(candidate):
                return candidate
        names = facts.get("name", [])
        if not names:
            full_names = facts.get("full_name", [])
            if not full_names:
                return None
            candidate = full_names[0].strip()
            if not self._looks_like_user_name(candidate):
                return None
            return candidate.split()[0]
        candidate = names[0].strip()
        if not self._looks_like_user_name(candidate):
            return None
        return candidate

    def _init_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    field TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (field, value)
                )
                """
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._db_path), timeout=30)

    def _save_facts(self, facts: list[MemoryFact]) -> list[MemoryFact]:
        if not facts:
            return []
        dedup: dict[tuple[str, str], MemoryFact] = {(f.field, f.value): f for f in facts}
        saved: list[MemoryFact] = []
        now = self._now()
        with self._lock:
            with self._connect() as conn:
                for fact in dedup.values():
                    if fact.field in {"name", "full_name", "preferred_name"} and not self._looks_like_user_name(fact.value):
                        continue
                    if fact.field in self._SINGLE_FIELDS:
                        conn.execute("DELETE FROM facts WHERE field = ?", (fact.field,))
                    conn.execute(
                        """
                        INSERT INTO facts(field, value, created_at, updated_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(field, value)
                        DO UPDATE SET updated_at = excluded.updated_at
                        """,
                        (fact.field, fact.value, now, now),
                    )
                    saved.append(fact)
                conn.commit()
        return saved

    def _extract_facts(self, text: str) -> list[MemoryFact]:
        facts: list[MemoryFact] = []
        facts.extend(self._extract_single(text, "full_name", [r"\bfull name is (?P<v>[^,.!?]+)", r"\bfull name: (?P<v>[^,\n]+)"]))
        facts.extend(self._extract_single(text, "preferred_name", [r"\bpreferred name is (?P<v>[^,.!?]+)", r"\bpreferred name: (?P<v>[^,\n]+)"]))
        facts.extend(self._extract_single(text, "name", [r"\bmy name is (?P<v>[^,.!?]+)", r"\bi am called (?P<v>[^,.!?]+)", r"\bcall me (?P<v>[^,.!?]+)"]))
        facts.extend(
            self._extract_single(
                text,
                "gender",
                [
                    r"\bgender is (?P<v>male|female|boy|girl|man|woman)\b",
                    r"\bgender: (?P<v>male|female|boy|girl|man|woman)\b",
                    r"\bi am (?:a )?(?P<v>male|female|boy|girl|man|woman)\b",
                    r"\bhe is (?:a )?(?P<v>male|female|boy|girl|man|woman)\b",
                    r"\bshe is (?:a )?(?P<v>male|female|boy|girl|man|woman)\b",
                ],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "age",
                [
                    r"\bmy age is (?P<v>\d{1,3})\b",
                    r"\bi am (?P<v>\d{1,3}) years old\b",
                    r"\bi'm (?P<v>\d{1,3}) years old\b",
                    r"\bi am (?P<v>\d{1,3})\b",
                    r"\bi'm (?P<v>\d{1,3})\b",
                ],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "country",
                [r"\bmy country is (?P<v>[^.!?]+)", r"\bcountry: (?P<v>[^,\n]+)"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "education",
                [r"\bi am studying (?P<v>[^.!?]+)", r"\bi study (?P<v>[^.!?]+)", r"\bmy education is (?P<v>[^.!?]+)"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "english_level",
                [r"\bmy english level is (?P<v>[^.!?\n]+)", r"\benglish level: (?P<v>[^,\n]+)"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "occupation",
                [
                    r"\bi work as (?:an? )?(?P<v>[^.!?]+)",
                    r"\bmy job is (?:an? )?(?P<v>[^.!?]+)",
                    r"\bi am (?:an? )(?P<v>developer|engineer|student|designer|manager|teacher|doctor|freelancer|ceo|founder)\b",
                    r"\bi am the (?P<v>founder(?: and ceo)?|ceo(?: and founder)?) of [^.!?]+",
                ],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "location",
                [r"\bi live in (?P<v>[^.!?]+)", r"\bi am from (?P<v>[^.!?]+)"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "current_project",
                [r"\bi am working on (?P<v>[^.!?]+)", r"\bmy project is (?P<v>[^.!?]+)", r"\bi am building (?P<v>[^.!?]+)"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "future_goal",
                [r"\bmy future goal is (?P<v>[^.!?]+)", r"\bmy goal is (?P<v>[^.!?]+)", r"\bi want to (?P<v>[^.!?]+)"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "dream_university",
                [r"\bdream university is (?P<v>[^.!?\n]+)", r"\bdream university: (?P<v>[^,\n]+)"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "company_name",
                [
                    r"\bcompany name is (?P<v>[^.!?\n]+)",
                    r"\bcompany name: (?P<v>[^,\n]+)",
                    r"\b(?:founder|ceo|founder and ceo|ceo and founder) of (?P<v>[^.!?\n]+)",
                ],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "domain",
                [r"\bdomain is (?P<v>[A-Za-z0-9.-]+\.[A-Za-z]{2,})", r"\bdomain:\s*(?P<v>[A-Za-z0-9.-]+\.[A-Za-z]{2,})"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "chess_elo",
                [r"\bchess elo(?:\s*~|\s+is)?\s*(?P<v>\d{3,4})\b", r"\bchess elo:\s*(?P<v>[^,\n]+)"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "phone_number",
                [r"\bmy phone number is (?P<v>[+\d][\d\s\-()]{6,})", r"\bmy number is (?P<v>[+\d][\d\s\-()]{6,})"],
            )
        )
        facts.extend(
            self._extract_single(
                text,
                "email",
                [r"\bmy email is (?P<v>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", r"\breach me at (?P<v>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"],
            )
        )

        facts.extend(
            self._extract_list(
                text,
                "friends",
                [r"\bmy friend(?:'s)? name is (?P<v>[^,.!?]+)", r"\bmy friends are (?P<v>[^.!?]+)"],
            )
        )
        facts.extend(
            self._extract_list(
                text,
                "favorite_songs",
                [r"\bmy favorite song is (?P<v>[^.!?]+)", r"\bmy favorite songs are (?P<v>[^.!?]+)"],
            )
        )
        facts.extend(
            self._extract_list(
                text,
                "apps_used",
                [r"\bi use (?:the app )?(?P<v>[^.!?]+)", r"\bi usually use (?P<v>[^.!?]+)", r"\bi work with (?P<v>[^.!?]+)"],
            )
        )

        # explicit key=value support, ex: "remember email = me@example.com"
        if "=" in text:
            key, value = text.split("=", 1)
            field = self._resolve_field(key.strip())
            clean_value = self._clean_value(value)
            if field and clean_value:
                facts.append(MemoryFact(field=field, value=clean_value))

        facts.extend(self._extract_colon_facts(text))

        return facts

    def _extract_colon_facts(self, text: str) -> list[MemoryFact]:
        results: list[MemoryFact] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            line = re.sub(r"^[^A-Za-z0-9]+", "", line)
            if ":" not in line:
                continue
            key_raw, value_raw = line.split(":", 1)
            key = " ".join(key_raw.strip().lower().split())
            value = self._clean_value(value_raw)
            if not key or not value:
                continue
            field = self._resolve_field(key)
            if not field:
                continue
            if field in {"name", "full_name", "preferred_name"} and not self._looks_like_user_name(value):
                continue
            if field in {"friends", "favorite_songs", "apps_used"}:
                for part in self._split_candidates(value):
                    if part:
                        results.append(MemoryFact(field=field, value=part))
                continue
            results.append(MemoryFact(field=field, value=value))
        return results

    def developer_summary(self) -> str:
        if not self._enabled:
            return "I was developed by Eusha Ibna Akbor."
        facts = self.get_all()
        if not facts:
            return "I was developed by Eusha Ibna Akbor."

        preferred = self.preferred_name() or "Eusha"
        full_name = (
            (facts.get("full_name", []) or [None])[0]
            or (facts.get("name", []) or [None])[0]
            or "Eusha Ibna Akbor"
        )
        age = (facts.get("age", []) or [None])[0]
        gender = ((facts.get("gender", []) or [None])[0] or "").lower()
        country = (facts.get("country", []) or [None])[0]
        education = (facts.get("education", []) or [None])[0]
        future_goal = (facts.get("future_goal", []) or [None])[0]
        company = (facts.get("company_name", []) or [None])[0]
        domain = (facts.get("domain", []) or [None])[0]
        chess = (facts.get("chess_elo", []) or [None])[0]
        projects = (facts.get("current_project", []) or [])[:2]

        normalized_company = self._normalize_company_name(company)
        normalized_domain = self._clean_value(domain) if domain else None
        if normalized_domain and "rheadev.co" in normalized_domain.lower():
            normalized_domain = "rheadev.co"

        subject = "He"
        possessive = "His"
        if gender in {"female", "girl", "woman"}:
            subject = "She"
            possessive = "Her"
        elif gender in {"male", "boy", "man"}:
            subject = "He"
            possessive = "His"
        else:
            subject = "They"
            possessive = "Their"

        parts: list[str] = [f"My developer is {full_name} ({preferred})."]
        bio_bits: list[str] = []
        if age:
            bio_bits.append(f"{age} years old")
        if country:
            bio_bits.append(f"from {country}")
        if education:
            bio_bits.append(f"currently {education}")
        if bio_bits:
            parts.append(f"{subject} is {', '.join(bio_bits)}.")
        if chess:
            parts.append(f"{subject} is also a strong chess player with around {chess} ELO.")
        if normalized_company:
            if normalized_company.lower() == "raredev":
                company_line = f"{subject} is the founder and CEO of {normalized_company}"
            else:
                company_line = f"{subject} is the founder of {normalized_company}"
            if normalized_domain:
                company_line += f" ({normalized_domain})"
            parts.append(company_line + ".")
        if projects:
            parts.append(f"{subject} is building projects like {', '.join(projects)}.")
        if future_goal:
            parts.append(f"{possessive} long-term goal is {future_goal}.")
        return " ".join(parts)

    @staticmethod
    def _normalize_company_name(value: str | None) -> str | None:
        if not value:
            return None
        raw = " ".join(str(value).split())
        lower = raw.lower()
        if lower in {"raredev", "rare dev", "rare developers", "rare developer"}:
            return "RareDev"
        return raw

    def _extract_single(self, text: str, field: str, patterns: list[str]) -> list[MemoryFact]:
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            value = self._clean_value(match.group("v"))
            if field in {"name", "full_name", "preferred_name"} and not self._looks_like_user_name(value):
                continue
            if value:
                return [MemoryFact(field=field, value=value)]
        return []

    def _extract_list(self, text: str, field: str, patterns: list[str]) -> list[MemoryFact]:
        results: list[MemoryFact] = []
        for pattern in patterns:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                raw = self._clean_value(match.group("v"))
                if not raw:
                    continue
                parts = self._split_candidates(raw)
                for part in parts:
                    if part:
                        results.append(MemoryFact(field=field, value=part))
        return results

    @staticmethod
    def _split_candidates(value: str) -> list[str]:
        # Support comma-separated and "and" separated lists.
        chunks = re.split(r",| and ", value, flags=re.IGNORECASE)
        results: list[str] = []
        for chunk in chunks:
            clean = " ".join(chunk.strip().split())
            if clean:
                results.append(clean)
        return results or [value]

    def _resolve_field(self, text: str) -> str | None:
        lowered = text.strip().lower()
        normalized = re.sub(r"\b(my|the|about|please|that|this|me)\b", " ", lowered)
        normalized = " ".join(normalized.split())
        for token, field in sorted(
            self._FIELD_ALIASES.items(),
            key=lambda item: len(item[0]),
            reverse=True,
        ):
            if re.search(rf"\b{re.escape(token)}\b", normalized):
                return field
        return None

    @staticmethod
    def _label(field: str) -> str:
        return field.replace("_", " ")

    @staticmethod
    def _clean_value(value: str) -> str:
        cleaned = " ".join(value.strip().strip("'\"").split())
        cleaned = re.sub(r"\b(right now|currently|for now)\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
        if not cleaned:
            return ""
        if len(cleaned) > 160:
            cleaned = cleaned[:160].strip()
        return cleaned

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _looks_like_user_name(self, candidate: str) -> bool:
        value = " ".join(candidate.strip().split())
        if not value:
            return False
        if len(value) > 30:
            return False
        if value.lower() in self._DISALLOWED_NAME_VALUES:
            return False
        words = value.split()
        if len(words) > 4:
            return False
        if any(len(word) <= 2 for word in words):
            return False
        if not re.fullmatch(r"[A-Za-z][A-Za-z' -]{0,29}", value):
            return False
        return True
