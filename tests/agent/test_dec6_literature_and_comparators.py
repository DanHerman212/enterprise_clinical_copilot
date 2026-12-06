"""Regression tests for Dec 6 /ehr comparator matrix, /pubmed retrieval, and follow-up fixes."""

from __future__ import annotations

import asyncio

import pytest

from services.agent.engine import comparators
from services.agent.postprocess import followups
from services.mcp.tools import literature


# ---------------------------------------------------------------------------
# 1. score_benchmark_candidate: _THIRTY_DAY short-circuit fix
# ---------------------------------------------------------------------------


def test_score_benchmark_candidate_finds_30_day_horizon_in_abstract_when_rate_sentence_omits_it():
    rate_sentence = (
        "Among the inpatient and outpatient cohorts, there was no significant difference "
        "in unplanned readmissions (4.96% vs 3.72%)."
    )
    abstract_with_30d = (
        "METHODS: We evaluated 1,200 adult ACDF patients for 30-day outcomes after discharge. "
        f"RESULTS: {rate_sentence}"
    )
    abstract_with_90d = (
        "METHODS: We evaluated 1,200 adult ACDF patients for 90-day outcomes after discharge. "
        f"RESULTS: {rate_sentence}"
    )

    scored_30d = literature.score_benchmark_candidate(
        {"title": "ACDF cohort", "abstract": abstract_with_30d},
        condition="cervical spondylosis",
    )
    scored_90d = literature.score_benchmark_candidate(
        {"title": "ACDF cohort", "abstract": abstract_with_90d},
        condition="cervical spondylosis",
    )

    assert scored_30d["has_readmission_rate_sentence"] is True
    assert scored_90d["has_readmission_rate_sentence"] is True
    assert scored_30d["rank_score"] - scored_90d["rank_score"] == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# 2. _fetch progressive relaxation (scope="general")
# ---------------------------------------------------------------------------


def test_fetch_returns_first_pass_when_5_year_search_succeeds(monkeypatch):
    calls: list[tuple[str, int, int]] = []

    async def fake_search(query: str, *, retmax: int, reldate_days: int):
        calls.append((query, retmax, reldate_days))
        return {
            "query": query,
            "returned": 1,
            "articles": [{"pmid": "11111111", "title": "Recent trial"}],
        }

    monkeypatch.setattr(literature, "_search", fake_search)

    result = asyncio.run(literature._fetch("cellulitis readmission", 3))

    assert len(calls) == 1
    assert calls[0] == ("cellulitis readmission", 3, literature.RECENCY_DAYS)
    assert result["returned"] == 1
    assert result["query"] == "cellulitis readmission"


def test_fetch_fallback_1_widens_recency_to_15_years_preserving_query(monkeypatch):
    calls: list[tuple[str, int, int]] = []

    async def fake_search(query: str, *, retmax: int, reldate_days: int):
        calls.append((query, retmax, reldate_days))
        if reldate_days == literature.RECENCY_DAYS:
            return {"query": query, "returned": 0, "articles": [], "note": "none"}
        return {
            "query": query,
            "returned": 1,
            "articles": [{"pmid": "22222222", "title": "Older cohort"}],
        }

    monkeypatch.setattr(literature, "_search", fake_search)

    result = asyncio.run(literature._fetch("elderly cellulitis readmission", 3))

    assert len(calls) == 2
    assert calls[0][2] == literature.RECENCY_DAYS
    assert calls[1] == (
        "elderly cellulitis readmission",
        3,
        literature.READMISSION_RECENCY_YEARS * 366,
    )
    assert result["returned"] == 1
    assert result["query"] == "elderly cellulitis readmission"


def test_fetch_fallback_2_strips_low_specificity_modifiers_and_preserves_requested_query(monkeypatch):
    calls: list[tuple[str, int, int]] = []

    async def fake_search(query: str, *, retmax: int, reldate_days: int):
        calls.append((query, retmax, reldate_days))
        if query == "elderly cellulitis readmission":
            return {
                "query": query,
                "returned": 1,
                "articles": [{"pmid": "33333333", "title": "Cellulitis readmission"}],
            }
        return {"query": query, "returned": 0, "articles": [], "note": "none"}

    monkeypatch.setattr(literature, "_search", fake_search)

    requested = "elderly acute uncomplicated cellulitis readmission"
    result = asyncio.run(literature._fetch(requested, 3))

    assert calls == [
        (requested, 3, literature.RECENCY_DAYS),
        (requested, 3, literature.READMISSION_RECENCY_YEARS * 366),
        ("elderly cellulitis readmission", 3, literature.READMISSION_RECENCY_YEARS * 366),
    ]
    assert result["returned"] == 1
    assert result["query"] == requested


@pytest.mark.parametrize(
    "query",
    [
        "elderly AND acute cellulitis",
        "acute cellulitis OR erysipelas",
        "cellulitis NOT severe",
        "acute cellulitis[Title/Abstract]",
        '"acute uncomplicated cellulitis" readmission',
        "acute cellulitis",
        "acute uncomplicated",
    ],
)
def test_fetch_skips_modifier_stripping_for_explicit_pubmed_syntax_or_too_few_tokens(monkeypatch, query):
    calls: list[tuple[str, int]] = []

    async def fake_search(q: str, *, retmax: int, reldate_days: int):
        calls.append((q, reldate_days))
        return {"query": q, "returned": 0, "articles": [], "note": "none"}

    monkeypatch.setattr(literature, "_search", fake_search)

    result = asyncio.run(literature._fetch(query, 3))

    assert calls == [
        (query, literature.RECENCY_DAYS),
        (query, literature.READMISSION_RECENCY_YEARS * 366),
    ]
    assert result["returned"] == 0
    assert result["query"] == query


def test_fetch_stops_immediately_on_degraded_initial_search(monkeypatch):
    calls: list[str] = []

    async def fake_search(query: str, *, retmax: int, reldate_days: int):
        calls.append(query)
        return {
            "query": query,
            "returned": 0,
            "articles": [],
            "note": "PubMed literature search is temporarily unavailable.",
            "degraded": True,
        }

    monkeypatch.setattr(literature, "_search", fake_search)

    result = asyncio.run(literature._fetch("elderly acute uncomplicated cellulitis readmission", 3))

    assert len(calls) == 1
    assert result["degraded"] is True


# ---------------------------------------------------------------------------
# 3. comparators: 90000069 primary ACDF cohorts
# ---------------------------------------------------------------------------


CERVICAL_TARGET = comparators.ClinicalTarget(
    condition="cervical spondylotic myelopathy",
    procedure="anterior cervical discectomy and fusion",
    anchors=("cervical spondylotic myelopathy",),
    patient_age=41,
    patient_sex="female",
)


def _article(pmid: str, title: str, abstract: str, *, rank_score: float | None = None, has_rate: bool = True) -> dict:
    item = {
        "pmid": pmid,
        "title": title,
        "abstract": abstract,
        "journal": "Spine",
        "pub_date": "2020 Jan",
        "authors": "Author A",
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        "has_readmission_rate_sentence": has_rate,
    }
    if rank_score is not None:
        item["rank_score"] = rank_score
    return item


def test_candidate_pass_raises_cap_to_8_and_includes_procedure_in_search():
    seen_terms: list[list[str]] = []
    pool = [
        _article(
            f"4000000{i}",
            f"Primary ACDF readmission study {i}",
            "The 30-day readmission rate after ACDF was 3.2%.",
            rank_score=80.0 - i,
        )
        for i in range(10)
    ]

    async def search(terms, wide):
        seen_terms.append(list(terms))
        return {"query": "wide", "articles": pool}

    pass_ = asyncio.run(comparators.candidate_pass(search, CERVICAL_TARGET))

    assert comparators.MAX_EXTRACTION_CANDIDATES == 8
    assert seen_terms == [[
        "cervical spondylotic myelopathy",
        "anterior cervical discectomy and fusion",
    ]]
    assert len(pass_.aligned) == 8


def test_adult_cohorts_preexcludes_elderly_only_readmission_abstract_for_younger_patient():
    elderly_only = _article(
        "27246481",
        "30-day readmission after ACDF in the elderly population.",
        "METHODS: We reviewed ACDF cases. RESULTS: The 30-day readmission rate in the elderly population was 6.1%.",
    )
    mixed_age = _article(
        "27246482",
        "30-day readmission after ACDF across age groups.",
        (
            "RESULTS: The 30-day readmission rate in the elderly population was 6.1%. "
            "In patients aged 18 to 64 years, the 30-day readmission rate was 2.4%."
        ),
    )
    no_rate_sentence = _article(
        "27246483",
        "30-day outcomes after ACDF.",
        "RESULTS: In elderly patients, no patient was readmitted within 30 days.",
        has_rate=False,
    )

    kept, refused = comparators.adult_cohorts([elderly_only, mixed_age, no_rate_sentence], CERVICAL_TARGET)

    assert [a["pmid"] for a in kept] == ["27246482", "27246483"]
    assert [r["pmid"] for r in refused] == ["27246481"]
    assert "age" in refused[0]["reason"].lower()

    # When patient_age is None, elderly-only cohort is not pre-excluded.
    no_age_target = comparators.ClinicalTarget(
        condition="cervical spondylotic myelopathy",
        procedure="anterior cervical discectomy and fusion",
        anchors=("cervical spondylotic myelopathy",),
        patient_age=None,
    )
    kept_no_age, refused_no_age = comparators.adult_cohorts([elderly_only], no_age_target)
    assert [a["pmid"] for a in kept_no_age] == ["27246481"]
    assert refused_no_age == []


def test_candidate_pass_alignment_scoring_prefers_primary_acdf_over_revision_and_posterior():
    revision = _article(
        "31609801",
        "30-Day Postoperative Morbidity and Readmission Following Revision Anterior Cervical Discectomy and Fusion (ACDF).",
        "RESULTS: A 30-day readmission rate was 3.4% (N=39) after a revision ACDF.",
        rank_score=85.0,
    )
    posterior = _article(
        "31609802",
        "30-day readmission after posterior cervical fusion for myelopathy.",
        "RESULTS: The 30-day readmission rate was 7.2%.",
        rank_score=86.0,
    )
    primary = _article(
        "31609803",
        "30-day readmission after primary anterior cervical discectomy and fusion.",
        "RESULTS: Among 2,400 ACDF patients, the 30-day readmission rate was 2.5%.",
        rank_score=82.0,
    )
    anterior_vs_posterior = _article(
        "31609804",
        "Anterior versus posterior cervical fusion: 30-day readmission.",
        "RESULTS: The 30-day readmission rate was 2.9% after ACDF.",
        rank_score=81.0,
    )

    async def search(terms, wide):
        return {"query": "wide", "articles": [revision, posterior, primary, anterior_vs_posterior]}

    pass_ = asyncio.run(comparators.candidate_pass(search, CERVICAL_TARGET))

    # Primary (82 + 15 = 97) > Anterior vs Posterior (81 + 15 = 96) > Revision (85 + 15 - 25 = 75) > Posterior (86 - 25 = 61)
    assert [a["pmid"] for a in pass_.aligned] == ["31609803", "31609804", "31609801", "31609802"]
    # Raw rank_score on the article dicts is never mutated.
    assert primary["rank_score"] == 82.0
    assert revision["rank_score"] == 85.0
    assert posterior["rank_score"] == 86.0


# ---------------------------------------------------------------------------
# 4. followups.suggest: no "What else..." chip on 0-hit /pubmed turn
# ---------------------------------------------------------------------------


def test_zero_hit_pubmed_turn_does_not_emit_what_else_from_replayed_ehr_articles():
    state = {
        "tool_calls": [
            {
                "name": "search_literature",
                "args": {"query": "elderly acute uncomplicated cellulitis readmission"},
                "response": {
                    "query": "elderly acute uncomplicated cellulitis readmission",
                    "returned": 0,
                    "articles": [],
                    "note": "PubMed found no articles for this search.",
                },
            }
        ],
        "replayed_tool_calls": [
            {
                "name": "search_literature",
                "args": {"query": "cellulitis readmission"},
                "response": {
                    "query": "cellulitis readmission",
                    "returned": 1,
                    "articles": [
                        {"pmid": "99999991", "title": "Turn 1 /ehr comparator article"}
                    ],
                },
            }
        ],
        "command": "literature",
    }

    chips = followups.suggest(
        "/pubmed elderly acute uncomplicated cellulitis readmission",
        "No indexed PubMed studies were found for this query.",
        scope="literature",
        state=state,
        literature=True,
    )

    assert chips == []


def test_nonzero_hit_pubmed_turn_still_emits_what_else_chip():
    state = {
        "tool_calls": [
            {
                "name": "search_literature",
                "args": {"query": "cellulitis readmission"},
                "response": {
                    "query": "cellulitis readmission",
                    "returned": 1,
                    "articles": [{"pmid": "88888881", "title": "Cellulitis cohort"}],
                },
            }
        ],
        "replayed_tool_calls": [],
        "command": "literature",
    }

    chips = followups.suggest(
        "/pubmed cellulitis readmission",
        "A recent cohort reported a 7% 30-day readmission rate ^[1].",
        scope="literature",
        state=state,
        literature=True,
    )

    assert chips == ["What else does the published literature report on cellulitis readmission?"]
