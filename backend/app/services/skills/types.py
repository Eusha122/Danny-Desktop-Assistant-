from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class SkillStoredItem:
    skill_id: str
    name: str
    slug: str
    description: str
    status: str
    created_at_utc: datetime
    verified: bool
    verifier_report: str | None
    trigger_hints: list[str]
    capabilities: list[str]
    path: Path


@dataclass
class SkillPendingDetail:
    item: SkillStoredItem
    manifest: dict[str, Any]
    skill_source: str
    tests_source: str | None = None


@dataclass
class SkillVerificationResult:
    ok: bool
    report: str
    errors: list[str]
    warnings: list[str]


@dataclass
class SkillGenerationResult:
    item: SkillStoredItem
    verification: SkillVerificationResult
    preview: str
    used_template: bool = False


@dataclass
class SkillExecutionResult:
    item: SkillStoredItem
    output: dict[str, Any]
