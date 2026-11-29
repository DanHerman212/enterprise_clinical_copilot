"""Phase 1 MCP hardening regression tests (caching, pooling, R1 cache checks, regex fixes)."""

from __future__ import annotations

import asyncio
import xml.etree.ElementTree as ElementTree

import services.mcp.dependencies.features as features_pkg
from services.mcp.dependencies.features import bigquery_source
from services.mcp.dependencies.labs import synthetic as syn
from services.mcp.tools import labs, literature as lit, retrieval as rs


def test_bigquery_feature_source_caches_single_row_across_fetch_profile_and_exists(monkeypatch):
    calls = {"queries": 0}

    class _Row(dict):
        def items(self):
            return super().items()

    class _Job:
        def __init__(self, rows):
            self._rows = rows

        def result(self):
            return self._rows

    class _Client:
        def query(self, *args, **kwargs):
            calls["queries"] += 1
            return _Job([_Row({"anchor_age": 61, "gender": 0, "index_los_days": 8.0})])

    monkeypatch.setattr(bigquery_source, "feature_order", lambda: ["index_los_days"])
    source = bigquery_source.BigQueryFeatureSource(project="test", table="readmission.hybrid_features")
    source._client = _Client()

    first = source.fetch(90000015)
    second = source.fetch(90000015)
    profile = source.fetch_profile(90000015)
    assert source.exists(90000015) is True
    assert first == {"index_los_days": 8.0}
    assert second == {"index_los_days": 8.0}
    assert first is not second
    assert profile["index_los_days"] == "8"
    assert calls["queries"] == 1


def test_feature_source_singleton_reused_and_cleared(monkeypatch):
    constructed = {"count": 0}

    class _FakeBQ:
        def __init__(self):
            constructed["count"] += 1

        def clear_cache(self):
            pass

    monkeypatch.setattr(bigquery_source, "BigQueryFeatureSource", _FakeBQ)
    features_pkg.clear_feature_cache()
    a = features_pkg.get_feature_source()
    b = features_pkg.get_feature_source()
    assert a is b
    assert constructed["count"] == 1


def test_retrieval_caches_note_and_enforces_r1_isolation_on_cached_hit(monkeypatch):
    calls = {"queries": 0}

    class _FakeJob:
        def __init__(self, rows):
            self._rows = rows

        def result(self):
            return self._rows

    class _FakeBQ:
        def query(self, sql, job_config=None):
            calls["queries"] += 1
            if "LIMIT 1" in sql:
                return _FakeJob([{"note_id": "100-DS-1", "text": "Brief Hospital Course:\nStable."}])
            return _FakeJob([{"note_id": "100-DS-1", "hadm_id": 100, "text": "Brief Hospital Course:\nStable."}])

    monkeypatch.setattr(rs, "_bigquery", lambda: _FakeBQ())
    rs.clear_caches()

    nid, text = rs._fetch_note_row(100)
    assert nid == "100-DS-1"
    assert "Stable." in text
    assert rs._fetch_note_row(100) == ("100-DS-1", text)
    assert rs._fetch_texts(["100-DS-1"], 100) == {"100-DS-1": text}
    assert calls["queries"] == 1

    try:
        rs._fetch_texts(["100-DS-1"], 999)
        raise AssertionError("Expected IsolationViolation on cached foreign note")
    except rs.IsolationViolation:
        pass


def test_sections_for_query_uses_word_boundaries():
    assert "major_procedure" not in rs._sections_for_query("patient cooperation with therapy")
    assert "allergies" not in rs._sections_for_query("metallurgical exposure")
    assert "major_procedure" in rs._sections_for_query("what was the prior operation")
    assert "allergies" in rs._sections_for_query("any penicillin allergy")


def test_search_sections_excludes_admin_identifier_headers(monkeypatch):
    note = (
        "Name:  Jane Doe   Unit No:  12345\n\n"
        "Service: MEDICINE   Attending: Dr. Smith\n\n"
        "Brief Hospital Course:\nRecovered smoothly.\n"
    )
    monkeypatch.setattr(rs, "_fetch_note_row", lambda hadm: ("N-1", note))
    res = rs._search_sections(90000015)
    sections = [p["section"] for p in res["passages"]]
    assert sections == ["brief_hospital_course"]


def test_pediatric_filter_keeps_child_pugh_and_exclusion_criteria():
    assert lit.names_pediatric_population("Cirrhosis prognosis", "Journal", "Child-Pugh class B patients showed 14% 30-day readmission.") is False
    assert lit.names_pediatric_population("Adult HF", "JACC", "Adults aged >=18 were included; patients <18 years were excluded.") is False
    assert lit.names_pediatric_population("Outcomes", "BMJ", "We excluded children and adolescents.") is False
    assert lit.names_pediatric_population("Bronchiolitis", "Pediatrics", "30-day readmission in children aged 1-12.") is True


def test_readmission_rate_sentence_ignores_abbreviations():
    abstract = "Smith et al. compared 30-day readmission (12.4% vs. 8.1%) in 500 adults."
    assert lit.readmission_rate_sentence(abstract) == abstract


def test_search_literature_readmission_honors_email_guard_scope_and_max_results(monkeypatch):
    monkeypatch.setattr(lit, "NCBI_EMAIL", "")
    degraded = asyncio.run(lit.search_literature("heart failure", scope="readmission"))
    assert degraded["degraded"] is True

    invalid = asyncio.run(lit.search_literature("heart failure", scope="unknown"))
    assert invalid["error"] == "bad_request"

    seen = {}

    async def fake_benchmarks(terms, *, wide=False, max_results=25):
        seen["max_results"] = max_results
        return {"query": "q", "returned": 0, "articles": [], "note": "none"}

    monkeypatch.setattr(lit, "NCBI_EMAIL", "test@example.com")
    monkeypatch.setattr(lit, "search_readmission_benchmarks", fake_benchmarks)
    asyncio.run(lit.search_literature("heart failure", max_results=10, scope="readmission"))
    assert seen["max_results"] == 10


def test_get_lab_trends_uses_single_fetch_and_note_cache_for_nt_probnp(monkeypatch):
    fetches = {"count": 0}
    row = {
        "index_los_days": 5.0,
        "has_procedure": 0,
        "oncology_flag": 0,
        "sodium_last": 138.0,
    }

    class _Source:
        def fetch(self, hadm_id):
            fetches["count"] += 1
            return dict(row)

    monkeypatch.setattr(labs, "get_feature_source", lambda: _Source())
    monkeypatch.setattr(
        rs,
        "_fetch_note_row",
        lambda hadm_id: ("100-DS-1", "Brief Hospital Course:\nAcute decompensated heart failure."),
    )
    rs._fetch_note_row(90000015)

    # Seed retrieval's note cache directly for unit test
    rs._NOTE_ROW_CACHE[90000015] = (1e18, ("100-DS-1", "Acute decompensated heart failure."))
    res = asyncio.run(labs.get_lab_trends(90000015, analyte="nt_probnp"))
    assert fetches["count"] == 1
    assert res["returned"] == 1
    assert res["trends"][0]["key"] == "nt_probnp"


def test_get_lab_trends_returns_structured_error_on_source_failure(monkeypatch):
    class _BrokenSource:
        def fetch(self, hadm_id):
            raise RuntimeError("bq down")

    monkeypatch.setattr(labs, "get_feature_source", lambda: _BrokenSource())
    res = asyncio.run(labs.get_lab_trends(90000015))
    assert res["error"] == "feature_fetch_failed"
