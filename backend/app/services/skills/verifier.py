from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import re
from typing import Any

from .types import SkillVerificationResult


class SkillVerifierService:
    _ALLOWED_IMPORT_ROOTS = {
        "json",
        "re",
        "math",
        "datetime",
        "typing",
        "urllib",
    }
    _BLOCKED_IMPORT_ROOTS = {
        "os",
        "sys",
        "subprocess",
        "pathlib",
        "shutil",
        "socket",
        "ctypes",
        "importlib",
        "threading",
        "multiprocessing",
    }
    _BLOCKED_CALLS = {"eval", "exec", "compile", "open", "__import__", "input"}

    _ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
        ast.Module,
        ast.Import,
        ast.ImportFrom,
        ast.alias,
        ast.FunctionDef,
        ast.arguments,
        ast.arg,
        ast.Return,
        ast.Assign,
        ast.AnnAssign,
        ast.AugAssign,
        ast.Expr,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Store,
        ast.Del,
        ast.Attribute,
        ast.Subscript,
        ast.Slice,
        ast.Constant,
        ast.Dict,
        ast.List,
        ast.Tuple,
        ast.Set,
        ast.ListComp,
        ast.DictComp,
        ast.SetComp,
        ast.GeneratorExp,
        ast.comprehension,
        ast.If,
        ast.IfExp,
        ast.For,
        ast.While,
        ast.Break,
        ast.Continue,
        ast.Pass,
        ast.Try,
        ast.ExceptHandler,
        ast.Raise,
        ast.With,
        ast.withitem,
        ast.Compare,
        ast.BoolOp,
        ast.BinOp,
        ast.UnaryOp,
        ast.keyword,
        ast.JoinedStr,
        ast.FormattedValue,
        ast.And,
        ast.Or,
        ast.Not,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
        ast.Is,
        ast.IsNot,
        ast.In,
        ast.NotIn,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.BitOr,
        ast.USub,
        ast.UAdd,
    )

    _SAFE_BUILTINS: dict[str, Any] = {
        "__import__": __import__,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "callable": callable,
        "dict": dict,
        "enumerate": enumerate,
        "Exception": Exception,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": type,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "RuntimeError": RuntimeError,
    }

    def verify_pending_dir(self, skill_dir: Path) -> SkillVerificationResult:
        errors: list[str] = []
        warnings: list[str] = []

        manifest_path = skill_dir / "manifest.json"
        source_path = skill_dir / "skill.py"
        if not manifest_path.exists():
            errors.append("Missing required file: manifest.json")
            return self._finalize(errors, warnings)
        if not source_path.exists():
            errors.append("Missing required file: skill.py")
            return self._finalize(errors, warnings)

        try:
            manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"manifest.json is not valid JSON: {exc}")
            return self._finalize(errors, warnings)

        if not isinstance(manifest_raw, dict):
            errors.append("manifest.json must contain a JSON object.")
            return self._finalize(errors, warnings)

        source = source_path.read_text(encoding="utf-8")
        self._verify_manifest(manifest_raw, errors)
        self._verify_ast(source, errors, warnings)
        self._runtime_check(source, errors)
        return self._finalize(errors, warnings)

    def _verify_manifest(self, manifest: dict[str, Any], errors: list[str]) -> None:
        required = ("name", "slug", "description", "entrypoint", "run_function")
        for key in required:
            value = manifest.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"manifest.{key} must be a non-empty string.")

        slug = str(manifest.get("slug") or "").strip().lower()
        if slug and not re.fullmatch(r"[a-z0-9_]{2,64}", slug):
            errors.append(
                "manifest.slug must match [a-z0-9_] and be 2..64 chars."
            )

        entrypoint = str(manifest.get("entrypoint") or "")
        run_function = str(manifest.get("run_function") or "")
        if entrypoint != "skill.py":
            errors.append("manifest.entrypoint must be 'skill.py'.")
        if run_function != "run":
            errors.append("manifest.run_function must be 'run'.")

        for list_field in ("trigger_hints", "capabilities"):
            value = manifest.get(list_field, [])
            if value is None:
                continue
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                errors.append(f"manifest.{list_field} must be a list of strings.")

    def _verify_ast(
        self,
        source: str,
        errors: list[str],
        warnings: list[str],
    ) -> None:
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            errors.append(f"skill.py has syntax error: {exc}")
            return

        has_run = False
        for node in ast.walk(tree):
            if not isinstance(node, self._ALLOWED_AST_NODES):
                errors.append(f"Disallowed AST node: {type(node).__name__}")

            if isinstance(node, ast.FunctionDef) and node.name == "run":
                has_run = True

            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = (alias.name or "").split(".")[0]
                    self._verify_import(root, errors)
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                self._verify_import(root, errors)
            elif isinstance(node, ast.Call):
                call_name = self._call_name(node.func)
                if call_name and call_name in self._BLOCKED_CALLS:
                    errors.append(f"Disallowed function call: {call_name}")

        if not has_run:
            errors.append("skill.py must define run(input_text: str, context: dict) -> dict.")

        if "urllib" not in source and "http" in source.lower():
            warnings.append("Network-looking code without urllib import.")

    def _verify_import(self, root: str, errors: list[str]) -> None:
        if not root:
            errors.append("Relative imports are not allowed in generated skills.")
            return
        if root in self._BLOCKED_IMPORT_ROOTS:
            errors.append(f"Blocked import root: {root}")
            return
        if root not in self._ALLOWED_IMPORT_ROOTS:
            errors.append(f"Import not in allowlist: {root}")

    def _runtime_check(self, source: str, errors: list[str]) -> None:
        try:
            code = compile(source, "<generated_skill>", "exec")
        except SyntaxError as exc:
            errors.append(f"Compile failed: {exc}")
            return

        sandbox_globals: dict[str, Any] = {
            "__builtins__": self._SAFE_BUILTINS,
            "__name__": "__skill_verify__",
            "__package__": None,
        }
        try:
            exec(code, sandbox_globals, sandbox_globals)
        except Exception as exc:
            errors.append(f"Runtime import/exec failed: {exc}")
            return

        run_fn = sandbox_globals.get("run")
        if not callable(run_fn):
            errors.append("run function is missing or not callable.")
            return

        try:
            signature = inspect.signature(run_fn)
        except (TypeError, ValueError):
            errors.append("Could not inspect run() signature.")
            return

        params = list(signature.parameters.values())
        positional_count = sum(
            1
            for param in params
            if param.kind
            in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
        )
        if positional_count < 2:
            errors.append("run() must accept at least 2 positional parameters.")

    @staticmethod
    def _call_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        return None

    @staticmethod
    def _finalize(
        errors: list[str],
        warnings: list[str],
    ) -> SkillVerificationResult:
        if errors:
            report = "Verification failed: " + "; ".join(errors[:5])
            return SkillVerificationResult(
                ok=False,
                report=report,
                errors=errors,
                warnings=warnings,
            )
        if warnings:
            report = "Verified with warnings: " + "; ".join(warnings[:3])
        else:
            report = "Verified."
        return SkillVerificationResult(
            ok=True,
            report=report,
            errors=[],
            warnings=warnings,
        )
