"""Canonical OpenEuroLLM target language catalog & validation helpers.

Loads strictly from the locally vendored `configs/target-languages.yaml` snapshot
(mechanically synced from `OpenEuroLLM/training-data-collection/baby/languages.txt`) —
ZERO live GitHub / network fetches at runtime.

Usage in cleaning, filtering, and mixing scripts:
    from oellm_hub.languages import (
        load_target_languages,
        validate_languages,
        is_supported_language,
        normalize_language,
        add_language_validation_args,
    )

    # Strict validation (raises UnsupportedLanguageError on e.g. 'ka', 'ru', 'ja'):
    entries = validate_languages(["de", "fr", "ell_Grek", "nb"])

    # Explicit opt-in for experiments / diagnostics that intentionally include non-target languages:
    entries = validate_languages(["de", "ka"], allow_unsupported_language=True)
"""

from __future__ import annotations

import argparse
import functools
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import yaml

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "configs" / "target-languages.yaml"


class UnsupportedLanguageError(ValueError):
    """Raised when one or more requested language codes are not in the OpenEuroLLM target list."""

    def __init__(self, unsupported: list[str], message: str | None = None) -> None:
        self.unsupported = unsupported
        if message is None:
            message = (
                f"Unsupported language code(s) not in OpenEuroLLM target list: {unsupported}. "
                "Pass allow_unsupported_language=True (or --allow-unsupported-language) to override explicitly."
            )
        super().__init__(message)


@dataclass(frozen=True)
class LanguageEntry:
    iso_639_3: str
    iso_639_1: str
    name: str
    cohort: str
    cohort_label: str
    primary_flores_code: str
    script_codes: tuple[str, ...]
    scripts: tuple[str, ...]
    aliases_iso_639_3: tuple[str, ...] = ()
    aliases_iso_639_1: tuple[str, ...] = ()
    is_extension: bool = False


class TargetLanguageCatalog:
    """In-memory index over the vendored OpenEuroLLM target-languages.yaml snapshot."""

    def __init__(self, raw: dict, source_path: Path) -> None:
        self.raw = raw
        self.source_path = source_path
        self.source_meta: dict = raw.get("source") or {}
        self.cohorts: dict[str, str] = raw.get("cohorts") or {}
        self.entries: tuple[LanguageEntry, ...] = tuple(
            self._to_entry(d, is_extension=False) for d in (raw.get("languages") or [])
        )
        self.extensions: tuple[LanguageEntry, ...] = tuple(
            self._to_entry(d, is_extension=True) for d in (raw.get("optional_project_extensions") or [])
        )
        self._lookup_core: dict[str, LanguageEntry] = {}
        self._lookup_with_ext: dict[str, LanguageEntry] = {}
        for e in self.entries:
            self._index_entry(self._lookup_core, e)
            self._index_entry(self._lookup_with_ext, e)
        for e in self.extensions:
            self._index_entry(self._lookup_with_ext, e)

    @staticmethod
    def _to_entry(d: dict, is_extension: bool) -> LanguageEntry:
        return LanguageEntry(
            iso_639_3=str(d["iso_639_3"]),
            iso_639_1=str(d.get("iso_639_1") or ""),
            name=str(d["name"]),
            cohort=str(d["cohort"]),
            cohort_label=str(d.get("cohort_label") or d["cohort"]),
            primary_flores_code=str(d.get("primary_flores_code") or ""),
            script_codes=tuple(d.get("script_codes") or ()),
            scripts=tuple(d.get("scripts") or ()),
            aliases_iso_639_3=tuple(d.get("aliases_iso_639_3") or ()),
            aliases_iso_639_1=tuple(d.get("aliases_iso_639_1") or ()),
            is_extension=is_extension,
        )

    @staticmethod
    def _index_entry(table: dict[str, LanguageEntry], e: LanguageEntry) -> None:
        keys = [
            e.iso_639_3,
            e.iso_639_1,
            e.name,
            e.primary_flores_code,
            *e.script_codes,
            *e.aliases_iso_639_3,
            *e.aliases_iso_639_1,
        ]
        for k in keys:
            if k:
                table.setdefault(k.strip().lower(), e)

    def normalize(self, code: str, include_extensions: bool = False) -> LanguageEntry | None:
        """Resolve ISO-639-1, ISO-639-3, FLORES `lang_Script`, BCP-47 (`de-DE`), or name to canonical LanguageEntry."""
        if not code or not isinstance(code, str):
            return None
        table = self._lookup_with_ext if include_extensions else self._lookup_core
        cleaned = code.strip().lower()
        if cleaned in table:
            return table[cleaned]
        # Handle BCP-47 / locale tags like `de-DE`, `cs_CZ`, `es-MX`, `pt_BR`
        if "-" in cleaned or "_" in cleaned:
            prefix = cleaned.replace("-", "_").split("_")[0]
            if prefix in table:
                return table[prefix]
        return None

    def is_supported(self, code: str, include_extensions: bool = False) -> bool:
        return self.normalize(code, include_extensions=include_extensions) is not None

    def codes(
        self,
        fmt: str = "iso_639_1",
        cohort: str | None = None,
        include_extensions: bool = False,
        exclude_en: bool = False,
    ) -> list[str]:
        """Return canonical target language codes in `iso_639_1`, `iso_639_3`, or `flores` format."""
        pool = list(self.entries) + (list(self.extensions) if include_extensions else [])
        out: list[str] = []
        for e in pool:
            if cohort and e.cohort != cohort:
                continue
            if exclude_en and e.iso_639_3 == "eng":
                continue
            if fmt in ("iso1", "iso_639_1", "iso2"):
                val = e.iso_639_1 or e.iso_639_3
            elif fmt in ("iso3", "iso_639_3"):
                val = e.iso_639_3
            elif fmt in ("flores", "script", "primary_flores_code"):
                val = e.primary_flores_code
            else:
                raise ValueError(f"Unknown language code format: {fmt!r}")
            if val and val not in out:
                out.append(val)
        return out

    def validate(
        self,
        requested: Iterable[str],
        *,
        allow_unsupported_language: bool = False,
        include_extensions: bool = False,
    ) -> list[LanguageEntry | None]:
        """Validate a sequence of language codes against the OpenEuroLLM target list.

        Raises `UnsupportedLanguageError` if any code is unsupported unless
        `allow_unsupported_language=True` (in which case a warning is emitted).
        """
        resolved: list[LanguageEntry | None] = []
        unsupported: list[str] = []
        for raw_code in requested:
            entry = self.normalize(raw_code, include_extensions=include_extensions)
            if entry is None:
                unsupported.append(raw_code)
            resolved.append(entry)

        if unsupported:
            if allow_unsupported_language:
                warnings.warn(
                    f"Proceeding with unsupported non-target language(s) because allow_unsupported_language=True: {unsupported}",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                raise UnsupportedLanguageError(unsupported)
        return resolved

    def snapshot_age_days(self) -> float | None:
        synced = self.source_meta.get("synced_at_utc")
        if not synced:
            return None
        try:
            dt = datetime.fromisoformat(str(synced).replace("Z", "+00:00"))
            return (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0
        except Exception:
            return None


@functools.lru_cache(maxsize=4)
def load_target_languages(config_path: Path | str | None = None) -> TargetLanguageCatalog:
    """Load the cached local `configs/target-languages.yaml` snapshot (zero network calls)."""
    path = Path(config_path) if config_path else DEFAULT_CATALOG_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Vendored target-languages catalog not found at {path}. "
            "Run `python3 scripts/sync_target_languages.py --update` to generate it."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return TargetLanguageCatalog(raw, path)


def normalize_language(code: str, *, include_extensions: bool = False) -> LanguageEntry | None:
    return load_target_languages().normalize(code, include_extensions=include_extensions)


def is_supported_language(code: str, *, include_extensions: bool = False) -> bool:
    return load_target_languages().is_supported(code, include_extensions=include_extensions)


def validate_languages(
    codes: Iterable[str],
    *,
    allow_unsupported_language: bool = False,
    include_extensions: bool = False,
) -> list[LanguageEntry | None]:
    return load_target_languages().validate(
        codes,
        allow_unsupported_language=allow_unsupported_language,
        include_extensions=include_extensions,
    )


def add_language_validation_args(parser: argparse.ArgumentParser) -> None:
    """Attach standard OpenEuroLLM language selection & override flags to any CLI script."""
    parser.add_argument(
        "--languages",
        default="",
        help="Optional comma-separated target language codes (ISO-639-1, ISO-639-3, or FLORES lang_Script). "
             "Validated against configs/target-languages.yaml unless --allow-unsupported-language is set.",
    )
    parser.add_argument(
        "--include-project-extensions",
        action="store_true",
        help="Also allow project extensions declared in target-languages.yaml (e.g. fao/Faroese).",
    )
    parser.add_argument(
        "--allow-unsupported-language",
        action="store_true",
        help="Allow language codes outside the canonical OpenEuroLLM target language list (emits warning).",
    )
