"""Runtime contracts for MCP tool results."""

from math import isfinite
from typing import Any, NotRequired, TypedDict, cast


class ToolError(TypedDict, total=False):
    hadm_id: int
    error: str
    message: str
    feature_source: str


class PredictionFactor(TypedDict):
    feature: str
    contribution: float
    direction: str
    value: NotRequired[int | float | None]


class PredictionResult(TypedDict):
    hadm_id: int
    probability: float
    threshold: float
    decision: int
    base_value: float
    top_factors: list[PredictionFactor]
    model_version: str
    feature_source: str


class AdmissionProfileResult(TypedDict):
    """The readable profile behind one risk score."""

    hadm_id: int
    profile: dict[str, str]
    feature_source: str


class RetrievalPassage(TypedDict):
    id: str
    section: str
    text: str
    score: NotRequired[float]
    retrieval: NotRequired[str]
    granularity: NotRequired[str]
    medication_source: NotRequired[str]


class RetrievalResult(TypedDict):
    hadm_id: int
    query: str
    returned: int
    passages: list[RetrievalPassage]
    note: NotRequired[str]
    dedicated_section_present: NotRequired[bool]


class LiteratureArticle(TypedDict):
    """One PubMed record, as the console renders it and the model cites it."""

    pmid: str
    title: str
    journal: str
    journal_abbrev: NotRequired[str]
    pub_date: str
    authors: str
    abstract: str
    url: str
    rank_score: NotRequired[float]
    sample_size_n: NotRequired[int | None]
    has_readmission_rate_sentence: NotRequired[bool]


class LiteratureResult(TypedDict):
    """A literature search. Not scoped to an admission, unlike every other result here."""

    query: str
    returned: int
    articles: list[LiteratureArticle]
    note: NotRequired[str]
    degraded: NotRequired[bool]


class ToolContractError(ValueError):
    """An MCP tool returned a payload outside its declared contract."""


def tool_error(
    code: str,
    message: str,
    *,
    hadm_id: int | None = None,
    feature_source: str | None = None,
) -> ToolError:
    """Create the common structured error payload used by MCP tools."""
    payload: ToolError = {"error": code, "message": message}
    if hadm_id is not None:
        payload["hadm_id"] = hadm_id
    if feature_source is not None:
        payload["feature_source"] = feature_source
    return payload


def _validate_error(payload: dict[str, Any]) -> ToolError:
    if not isinstance(payload.get("error"), str) or not isinstance(
        payload.get("message"), str
    ):
        raise ToolContractError("Tool error payload is malformed.")
    return cast(ToolError, payload)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def validate_prediction_result(payload: Any) -> PredictionResult | ToolError:
    if not isinstance(payload, dict):
        raise ToolContractError("Prediction payload is not an object.")
    if "error" in payload:
        return _validate_error(payload)
    required = (
        "hadm_id", "probability", "threshold", "decision", "base_value",
        "top_factors", "model_version", "feature_source",
    )
    if any(field not in payload for field in required):
        raise ToolContractError("Prediction payload is missing a required field.")
    if not isinstance(payload["hadm_id"], int) or isinstance(payload["hadm_id"], bool):
        raise ToolContractError("Prediction hadm_id is invalid.")
    if any(not _number(payload[field]) for field in ("probability", "threshold", "base_value")):
        raise ToolContractError("Prediction numeric fields are invalid.")
    if not isinstance(payload["decision"], int) or isinstance(payload["decision"], bool):
        raise ToolContractError("Prediction decision is invalid.")
    if not isinstance(payload["model_version"], str) or not isinstance(
        payload["feature_source"], str
    ):
        raise ToolContractError("Prediction provenance is invalid.")
    factors = payload["top_factors"]
    if not isinstance(factors, list):
        raise ToolContractError("Prediction factors are invalid.")
    for factor in factors:
        if not isinstance(factor, dict) or not isinstance(factor.get("feature"), str):
            raise ToolContractError("Prediction factor is malformed.")
        if not _number(factor.get("contribution")) or not isinstance(
            factor.get("direction"), str
        ):
            raise ToolContractError("Prediction factor is malformed.")
    return cast(PredictionResult, payload)


def validate_retrieval_result(payload: Any) -> RetrievalResult | ToolError:
    if not isinstance(payload, dict):
        raise ToolContractError("Retrieval payload is not an object.")
    if "error" in payload:
        return _validate_error(payload)
    required = ("hadm_id", "query", "returned", "passages")
    if any(field not in payload for field in required):
        raise ToolContractError("Retrieval payload is missing a required field.")
    if not isinstance(payload["hadm_id"], int) or isinstance(payload["hadm_id"], bool):
        raise ToolContractError("Retrieval hadm_id is invalid.")
    if not isinstance(payload["query"], str) or not isinstance(payload["returned"], int):
        raise ToolContractError("Retrieval metadata is invalid.")
    passages = payload["passages"]
    if not isinstance(passages, list) or payload["returned"] != len(passages):
        raise ToolContractError("Retrieval passages are inconsistent.")
    for passage in passages:
        if not isinstance(passage, dict) or any(
            not isinstance(passage.get(field), str)
            for field in ("id", "section", "text")
        ):
            raise ToolContractError("Retrieval passage is malformed.")
        if "granularity" in passage and not isinstance(passage["granularity"], str):
            raise ToolContractError("Retrieval passage granularity is invalid.")
        if passage.get("retrieval") == "deterministic":
            continue
        if not _number(passage.get("score")):
            raise ToolContractError("Retrieval passage is malformed.")
    return cast(RetrievalResult, payload)


def validate_literature_result(payload: Any) -> LiteratureResult | ToolError:
    if not isinstance(payload, dict):
        raise ToolContractError("Literature payload is not an object.")
    if "error" in payload:
        return _validate_error(payload)
    required = ("query", "returned", "articles")
    if any(field not in payload for field in required):
        raise ToolContractError("Literature payload is missing a required field.")
    if not isinstance(payload["query"], str) or not isinstance(payload["returned"], int):
        raise ToolContractError("Literature metadata is invalid.")
    articles = payload["articles"]
    if not isinstance(articles, list) or payload["returned"] != len(articles):
        raise ToolContractError("Literature articles are inconsistent.")
    for article in articles:
        if not isinstance(article, dict) or any(
            not isinstance(article.get(field), str)
            for field in ("pmid", "title", "journal", "pub_date", "authors",
                          "abstract", "url")
        ):
            raise ToolContractError("Literature article is malformed.")
        if not article["pmid"]:
            raise ToolContractError("Literature article has no pmid.")
        if "journal_abbrev" in article and not isinstance(article["journal_abbrev"], str):
            raise ToolContractError("Literature article has a malformed journal_abbrev.")
    if "degraded" in payload and not isinstance(payload["degraded"], bool):
        raise ToolContractError("Literature degraded flag is invalid.")
    return cast(LiteratureResult, payload)


class LabTrendPoint(TypedDict):
    """One timepoint. `flag` is the reading against the reference interval."""

    day: float
    value: float
    flag: str


class LabTrendSeries(TypedDict):
    """One measure's course across the admission."""

    key: str
    label: str
    unit: str
    reference_low: float
    reference_high: float
    decimals: int
    anchored: list[str]
    series: list[LabTrendPoint]


class LabTrendResult(TypedDict):
    """Synthetic lab trajectories for one admission."""

    hadm_id: int
    returned: int
    trends: list[LabTrendSeries]
    synthetic: bool
    source: str
    note: NotRequired[str]


_LAB_FLAGS = frozenset({"normal", "low", "high", "critical_low", "critical_high"})


def _validate_lab_point(point: Any) -> None:
    if not isinstance(point, dict):
        raise ToolContractError("Lab-trend point is not an object.")
    if not _number(point.get("day")) or not _number(point.get("value")):
        raise ToolContractError("Lab-trend point is not numeric.")
    if point.get("flag") not in _LAB_FLAGS:
        raise ToolContractError(
            f"Lab-trend flag {point.get('flag')!r} is not one this contract defines."
        )


def _validate_lab_series(series: Any) -> None:
    if not isinstance(series, dict):
        raise ToolContractError("Lab-trend series is not an object.")
    for field in ("key", "label", "unit"):
        if not isinstance(series.get(field), str) or not series[field]:
            raise ToolContractError(f"Lab-trend series {field} is invalid.")
    if any(not _number(series.get(field))
           for field in ("reference_low", "reference_high")):
        raise ToolContractError("Lab-trend reference interval is invalid.")
    if not isinstance(series.get("decimals"), int) or isinstance(series["decimals"], bool):
        raise ToolContractError("Lab-trend decimals is invalid.")
    if not isinstance(series.get("anchored"), list):
        raise ToolContractError("Lab-trend `anchored` is not a list.")
    points = series.get("series")
    if not isinstance(points, list) or not points:
        raise ToolContractError("Lab-trend series carries no points.")
    for point in points:
        _validate_lab_point(point)


def validate_lab_trend_result(payload: Any) -> LabTrendResult | ToolError:
    if not isinstance(payload, dict):
        raise ToolContractError("Lab-trend payload is not an object.")
    if "error" in payload:
        return _validate_error(payload)
    required = ("hadm_id", "returned", "trends", "synthetic", "source")
    if any(field not in payload for field in required):
        raise ToolContractError("Lab-trend payload is missing a required field.")
    if not isinstance(payload["hadm_id"], int) or isinstance(payload["hadm_id"], bool):
        raise ToolContractError("Lab-trend hadm_id is invalid.")
    if payload["synthetic"] is not True:
        raise ToolContractError("Lab-trend payload does not declare itself synthetic.")
    if not isinstance(payload["source"], str) or not payload["source"]:
        raise ToolContractError("Lab-trend payload does not name its source.")
    trends = payload["trends"]
    if not isinstance(trends, list):
        raise ToolContractError("Lab-trend `trends` is not a list.")
    if payload["returned"] != len(trends):
        raise ToolContractError("Lab-trend count does not match the series returned.")
    for series in trends:
        _validate_lab_series(series)
    return cast(LabTrendResult, payload)


def validate_admission_profile_result(
    payload: Any,
) -> AdmissionProfileResult | ToolError:
    """The readable profile behind one risk score."""
    if not isinstance(payload, dict):
        raise ToolContractError("Admission-profile payload is not an object.")
    if "error" in payload:
        return _validate_error(payload)
    if any(field not in payload for field in ("hadm_id", "profile", "feature_source")):
        raise ToolContractError("Admission-profile payload is missing a required field.")
    if not isinstance(payload["hadm_id"], int) or isinstance(payload["hadm_id"], bool):
        raise ToolContractError("Admission-profile hadm_id is invalid.")
    profile = payload["profile"]
    if not isinstance(profile, dict):
        raise ToolContractError("Admission-profile profile is not an object.")
    for key, value in profile.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ToolContractError("Admission-profile value is not a string.")
    if not isinstance(payload["feature_source"], str) or not payload["feature_source"]:
        raise ToolContractError("Admission-profile feature_source is invalid.")
    return cast(AdmissionProfileResult, payload)


TOOL_CONTRACTS = {
    "predict_readmission": validate_prediction_result,
    "rag_search": validate_retrieval_result,
    "rag_search_sections": validate_retrieval_result,
    "discharge_medications": validate_retrieval_result,
    "search_literature": validate_literature_result,
    "get_lab_trends": validate_lab_trend_result,
    "get_admission_profile": validate_admission_profile_result,
}


def validate_tool_result(name: str, payload: Any) -> dict[str, Any]:
    """Validate one tool's payload against that tool's contract."""
    validator = TOOL_CONTRACTS.get(name)
    if validator is None:
        return payload
    return validator(payload)
