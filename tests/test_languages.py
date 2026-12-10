"""Unit tests for canonical OpenEuroLLM target-language catalog & validation."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from oellm_hub.languages import (
    UnsupportedLanguageError,
    is_supported_language,
    load_target_languages,
    normalize_language,
    validate_languages,
)


def test_catalog_loaded_from_vendored_snapshot():
    cat = load_target_languages()
    assert len(cat.entries) == 36
    assert cat.source_meta["repo"] == "OpenEuroLLM/training-data-collection"
    assert cat.source_meta["path"] == "baby/languages.txt"
    assert len(cat.source_meta["commit_sha"]) == 40
    assert set(cat.cohorts.keys()) == {
        "eu_official",
        "co_official_in_member_states",
        "candidate_eu_members",
        "closely_associated_scandinavian",
    }


def test_normalization_aliases_and_locales():
    assert normalize_language("de").iso_639_3 == "deu"
    assert normalize_language("deu_Latn").iso_639_1 == "de"
    assert normalize_language("de-DE").iso_639_3 == "deu"
    assert normalize_language("ekk_Latn").iso_639_3 == "est"
    assert normalize_language("als_Latn").iso_639_3 == "sqi"
    assert normalize_language("lav_Latn").iso_639_3 == "lvs"
    assert normalize_language("nor_Latn").iso_639_3 == "nob"
    assert normalize_language("srp_Cyrl").iso_639_3 == "srp"
    assert normalize_language("srp_Latn").iso_639_3 == "srp"
    assert normalize_language("German").iso_639_3 == "deu"


def test_strict_validation_rejects_non_target_languages():
    for bad in ("ka", "kat", "kat_Geor", "ru", "rus_Cyrl", "ja", "jpn_Jpan", "zh", "zho_Hans"):
        assert not is_supported_language(bad)

    with pytest.raises(UnsupportedLanguageError) as exc_info:
        validate_languages(["de", "fr", "kat_Geor", "rus_Cyrl"])
    assert exc_info.value.unsupported == ["kat_Geor", "rus_Cyrl"]


def test_allow_unsupported_language_override_warns_and_succeeds():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = validate_languages(["de", "kat_Geor"], allow_unsupported_language=True)
    assert res[0].iso_639_3 == "deu"
    assert res[1] is None
    assert any("kat_Geor" in str(w.message) for w in caught)


def test_project_extension_faroese_opt_in():
    assert not is_supported_language("fao_Latn", include_extensions=False)
    assert is_supported_language("fao_Latn", include_extensions=True)
    res = validate_languages(["isl_Latn", "fao_Latn"], include_extensions=True)
    assert [e.iso_639_3 for e in res] == ["isl", "fao"]
