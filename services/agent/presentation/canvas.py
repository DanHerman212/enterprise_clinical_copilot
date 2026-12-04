"""The risk canvas: what a turn's evidence is drawn as."""

from services.agent.presentation import (
    A2UI_VERSION,
    AUDIENCE,
    CATALOG_ID,
    SURFACE_ID,
)
from services.agent.presentation.domain import _usable_articles, display_probability
from shared.labels import humanize

def _band(probability: float, threshold: float) -> str:
    """low = below threshold · borderline = threshold to threshold + 0.08."""
    if probability < threshold:
        return "low"
    if probability < threshold + 0.08:
        return "borderline"
    return "high"


def _usable_estimate(predict) -> dict | None:
    """Return predict only when it carries a real estimate (numeric probability + threshold)."""
    if not isinstance(predict, dict):
        return None
    try:
        float(predict["probability"])
        float(predict["threshold"])
    except (KeyError, TypeError, ValueError):
        return None
    return predict


_LITERATURE_EMPTY_NOTE = "No matching literature was found for this query."
_LITERATURE_UNAVAILABLE_NOTE = "PubMed literature search is temporarily unavailable."


def _literature_view(literature) -> tuple[list[dict], str, bool] | None:
    """The articles, the note, and whether the search was degraded — or None."""
    if not isinstance(literature, dict):
        return None
    if "error" in literature:
        return [], _LITERATURE_UNAVAILABLE_NOTE, True
    degraded = bool(literature.get("degraded"))
    articles = _usable_articles(literature)
    if articles:
        return articles, "", degraded
    note = literature.get("note")
    if isinstance(note, str) and note.strip():
        return [], note.strip(), degraded
    fallback = _LITERATURE_UNAVAILABLE_NOTE if degraded else _LITERATURE_EMPTY_NOTE
    return [], fallback, degraded


_BASELINE_SOURCE = "Enterprise Clinical Copilot"


_COMPARISON_HORIZON_DAYS = 30


def _source_label(comparator: dict) -> str:
    """`Journal · Year` — what the table calls a row. The pill's label, not a citation."""
    journal = str(comparator.get("journal") or "").strip()
    year = str(comparator.get("year") or "").strip()
    if year:
        return f"{journal} · {year}" if journal else year
    pub_date = str(comparator.get("pub_date") or "").strip()
    return journal or pub_date


def _matrix_row(comparator: dict) -> dict:
    """One verified comparator, in the shape the component draws."""
    pub_date = str(comparator.get("pub_date") or "").strip()
    year = str(comparator.get("year") or "").strip()
    if not year:
        digits = [part for part in pub_date.replace(",", " ").split() if part.isdigit()]
        year = digits[0] if digits and len(digits[0]) == 4 else ""
    return {
        "pmid": str(comparator.get("pmid") or "").strip(),
        "source": _source_label({**comparator, "year": year}),
        "title": str(comparator.get("title") or "").strip(),
        "authors": str(comparator.get("authors") or "").strip(),
        "journal": str(comparator.get("journal") or "").strip(),
        "journal_abbrev": str(comparator.get("journal_abbrev") or "").strip(),
        "year": year,
        "reported_rate": str(comparator.get("reported_rate") or "").strip(),
        "rate_kind": str(comparator.get("rate_kind") or "point").strip(),
        "cohort_summary": str(comparator.get("cohort_summary") or "").strip(),
        "evidence_tier": str(comparator.get("evidence_tier") or "").strip(),
        "horizon_days": int(comparator.get("horizon_days") or _COMPARISON_HORIZON_DAYS),
        "excerpt": str(comparator.get("rate_sentence") or "").strip(),
        "url": str(comparator.get("url") or "").strip(),
    }


def _draws_matrix(command: str | None, *, has_estimate: bool,
                  has_comparators: bool, eligible: bool = True) -> bool:
    """Whether this turn may carry the comparative cohort table at all."""
    if not eligible:
        return False
    if str(command or "").strip().lower() != "summarize":
        return False
    return bool(has_estimate or has_comparators)


def _comparative_matrix(estimate: dict | None,
                        comparators: list[dict] | None,
                        *, extraction_degraded: bool = False) -> dict | None:
    """This patient's estimate set against the published cohorts, or None."""
    rows = [_matrix_row(row) for row in comparators or [] if isinstance(row, dict)]
    if not rows and estimate is None:
        return None


    component: dict = {
        "id": "comparison",
        "component": "ComparativeRiskMatrix",
        "rows": rows,
        "baseline_note": "",
    }
    if not rows:
        component["baseline_note"] = (
            "The benchmark extraction did not complete on this run, so no published "
            "30-day readmission rate could be read for this admission's condition. This "
            "table shows the patient's own estimate alone; the comparison is missing, "
            "not empty. No cohort has been substituted."
            if extraction_degraded else
            "No published 30-day readmission rate for this admission's primary condition "
            "was stated in the abstracts retrieved for it, so this table shows the "
            "patient's own estimate alone. No cohort has been substituted."
        )
    if estimate is None:
        component["baseline_note"] = component["baseline_note"] or (
            "No readmission estimate was requested for this turn, so the table shows "
            "the published cohorts alone."
        )
        return component

    component["baseline"] = {
        "source": _BASELINE_SOURCE,
        "probability": float(estimate["probability"]),
        "threshold": float(estimate["threshold"]),
        "decision": int(estimate.get("decision") or 0),
        "cohort": "Index admission, this patient",
        "provenance": f"Model {estimate.get('model_version') or 'unknown'}",
    }
    return component


def _append_labs_component(
    components: list[dict],
    children: list[str],
    labs: dict | None,
    literature_view: tuple[list[dict], str, bool] | None,
) -> tuple[list | None, str]:
    """Attach the lab-trend card when present and not suppressed by a literature view."""
    lab_trends = (labs or {}).get("trends") if isinstance(labs, dict) else None
    if literature_view is not None and isinstance(lab_trends, list) and lab_trends:
        lab_trends = []
    if not (isinstance(lab_trends, list) and lab_trends):
        return lab_trends, ""
    count = len(lab_trends)
    lab_caption = (
        f"{count} laboratory trajector{'y' if count == 1 else 'ies'} across "
        "this admission."
    )
    children.append("labs")
    components.append({
        "id": "labs",
        "component": "LabTrendCard",
        "trends": lab_trends,
        "synthetic": bool((labs or {}).get("synthetic")),
        "note": str((labs or {}).get("note") or ""),
    })
    return lab_trends, lab_caption


def _append_risk_or_literature(
    components: list[dict],
    children: list[str],
    *,
    literature_view: tuple[list[dict], str, bool] | None,
    literature: dict | None,
    predict: dict | None,
    estimate: dict | None,
    comparison: dict | None,
    lab_caption: str,
    lab_trends: list | None,
    narrative: dict | None,
) -> str:
    """Attach literature, risk-estimate, and cohort comparison components; return fallback text."""
    if literature_view is not None:
        articles, note, degraded = literature_view
        if comparison is not None:
            children.append("comparison")
            components.append(comparison)
        if not articles:
            children += ["literature"]
            components.append({
                "id": "literature",
                "component": "LiteratureList",
                "articles": [],
                "note": note,
                "degraded": degraded,
            })
        query_text = (literature or {}).get("query") or ""
        if articles:
            return (
                f"{len(articles)} PubMed record"
                f"{'s' if len(articles) != 1 else ''} retrieved"
                + (f' for "{query_text}"' if query_text else "")
                + "."
            )
        return note

    if predict is not None and estimate is None:
        children += ["note"]
        components.append({
            "id": "note",
            "component": "Text",
            "text": "The readmission-risk service did not return "
                    "a usable estimate for this question.",
            "variant": "h2",
        })
        fallback = ("The readmission-risk service did not return a usable "
                    "estimate for this question.")
    elif estimate is None:
        fallback = lab_caption or (
            "No 30-day readmission risk estimate was requested for this question."
        )
    else:
        probability = float(estimate["probability"])
        threshold = float(estimate["threshold"])
        band = _band(probability, threshold)
        shown = display_probability(probability)
        factors = estimate.get("top_factors") or []

        children += ["risk"]
        components.append({
            "id": "risk",
            "component": "RiskInfluencers",
            "decision": int(estimate.get("decision") or 0),
            "probability": probability,
            "threshold": threshold,
            "factors": [
                {
                    "label": humanize(f["feature"]),
                    "contribution": float(f["contribution"]),
                    **({"direction": f["direction"]}
                       if isinstance(f.get("direction"), str) else {}),
                }
                for f in factors
            ],
        })
        if narrative is not None:
            fallback = narrative["text"]
        else:
            fallback = (
                f"{shown:.0%} 30-day readmission "
                f"probability ({shown:.2f}), {band} at a {threshold:.2f} threshold."
            )

    if comparison is not None and not (isinstance(lab_trends, list) and lab_trends):
        children.append("comparison")
        components.append(comparison)
    return fallback


def _provenance_and_eligibility(
    components: list[dict],
    children: list[str],
    *,
    literature_view: tuple[list[dict], str, bool] | None,
    literature: dict | None,
    estimate: dict | None,
    eligible: bool,
    fallback: str,
) -> tuple[list[dict], str]:
    """Append provenance caption and enforce inpatient eligibility gate on risk cards."""
    if literature_view is not None:
        articles, _, degraded = literature_view
        query_text = (literature or {}).get("query") or ""
        if degraded:
            prov_text: str | None = "PubMed · unavailable · A2UI canvas"
        else:
            prov_text = f"PubMed · {len(articles)} record(s)"
            if query_text:
                prov_text += f' for "{query_text[:80]}"'
            prov_text += " · A2UI canvas"
    elif estimate:
        model = estimate.get("model_version", "unknown")
        feature_source = estimate.get("feature_source", "unknown")
        prov_text = f"Model {model} · features from {feature_source} · A2UI canvas"
    else:
        prov_text = None

    if prov_text is not None:
        children.append("prov")
        components.append({
            "id": "prov",
            "component": "Text",
            "text": prov_text,
            "variant": "caption",
        })

    if not eligible:
        components = [
            c for c in components if c.get("component") != "RiskInfluencers"
        ]
        children[:] = [cid for cid in children if cid != "risk"]
        outpatient_note = (
            "Readmission risk does not apply to this record. It is an outpatient "
            "note, not an inpatient admission, and the 30-day model is defined over "
            "inpatient stays."
        )
        components.append({
            "id": "risk_outpatient",
            "component": "Text",
            "text": outpatient_note,
            "variant": "h2",
        })
        children.append("risk_outpatient")
        fallback = outpatient_note

    return components, fallback


def compose_risk_canvas(predict: dict | None, rag: dict | None,
                        cite: int = 1, sections: tuple[str, ...] = (),
                        source: dict | None = None,
                        literature: dict | None = None,
                        labs: dict | None = None,
                        medications: dict | None = None,
                        narrative: dict | None = None,
                        comparators: list[dict] | None = None,
                        command: str | None = None,
                        eligible: bool = True,
                        comparison_degraded: bool = False) -> dict:
    """Turn one predict (+ rag) payload into the A2UI risk-canvas envelope."""
    del rag, cite, sections, source
    components: list[dict] = [
        {"id": "root", "component": "Column", "children": []},
    ]
    children = components[0]["children"]

    if narrative is not None:
        children.append("narrative")
        components.append({
            "id": "narrative",
            "component": "CitedNarrative",
            "text": narrative["text"],
            "citations": narrative["citations"],
        })

    literature_view = _literature_view(literature)
    lab_trends, lab_caption = _append_labs_component(
        components, children, labs, literature_view,
    )
    estimate = _usable_estimate(predict)
    comparison = (
        _comparative_matrix(estimate, comparators,
                            extraction_degraded=comparison_degraded)
        if _draws_matrix(command, has_estimate=estimate is not None,
                         has_comparators=bool(comparators),
                         eligible=eligible) else None
    )
    fallback = _append_risk_or_literature(
        components,
        children,
        literature_view=literature_view,
        literature=literature,
        predict=predict,
        estimate=estimate,
        comparison=comparison,
        lab_caption=lab_caption,
        lab_trends=lab_trends,
        narrative=narrative,
    )

    if medications is not None and (medications.get("medications") or []):
        children.append("medications")
        components.append({
            "id": "medications",
            "component": "MedicationGrid",
            "medications": [
                {
                    "medication": str(row.get("medication") or ""),
                    "dosage": str(row.get("dosage") or ""),
                    "frequency": str(row.get("frequency") or ""),
                    "context": str(row.get("route") or ""),
                }
                for row in medications["medications"]
            ],
            "dropped_count": len(medications.get("dropped") or []),
            "returned_passages": int(medications.get("returned_passages") or 0),
        })

    components, fallback = _provenance_and_eligibility(
        components,
        children,
        literature_view=literature_view,
        literature=literature,
        estimate=estimate,
        eligible=eligible,
        fallback=fallback,
    )

    return {
        "surface_id": SURFACE_ID,
        "audience": AUDIENCE,
        "renders_prose": narrative is not None,
        "messages": [
            {"version": A2UI_VERSION,
             "createSurface": {"surfaceId": SURFACE_ID, "catalogId": CATALOG_ID}},
            {"version": A2UI_VERSION,
             "updateComponents": {"surfaceId": SURFACE_ID, "components": components}},
        ],
        "fallback_text": fallback,
    }
