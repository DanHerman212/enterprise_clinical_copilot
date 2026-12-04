"""Compose the A2UI v0.9 risk canvas and citation metadata for an answer."""

from __future__ import annotations

import re

from services.agent.postprocess.citations import (
    LAB_SECTION,
    MARKER_PATTERN,
    RETRIEVAL_TOOLS,
    EvidenceLedger,
    allowed_literature_pmids,
    cited_numbers,
    cited_pmids,
    citable_passages,
    extract_section,
    first_citation,
    intent_sections,
    literature_articles,
    literature_calls,
)
from services.agent.postprocess.evidence_state import SessionEvidenceState
from services.mcp.retrieval.sections import split_sentences
from services.agent.presentation.domain import (
    _LITERATURE_FIELDS,
    _usable_articles,
    is_matrix_eligible,
)
from shared.labels import (
    PILL_SECTION_LABELS as _PILL_SECTION_LABELS,
    SECTION_LABELS as _SECTION_LABELS,
    analytes_canonical,
    asks_about_labs,
    names_an_analyte,
    pill_journal_label as _pill_journal,
    pill_section_label as _pill_section_label,
    section_label as _section_label,
)

from services.agent.presentation.canvas import (
    _usable_estimate,
    compose_risk_canvas,
)


def predict_payload(tool_calls: list[dict]) -> dict | None:
    """The last `predict_readmission` response in a run, or None."""
    for call in reversed(tool_calls or []):
        if call.get("name") == "predict_readmission":
            return call.get("response") or None
    return None


def rag_payload(tool_calls: list[dict]) -> dict | None:
    """The retrieval evidence for this run, as ONE passage array."""
    rag_calls = [call for call in tool_calls or []
                 if call.get("name") in RETRIEVAL_TOOLS
                 and isinstance(call.get("response"), dict)]
    if not rag_calls:
        return None
    if len(rag_calls) == 1:
        return rag_calls[0]["response"]

    merged = dict(rag_calls[0]["response"])
    passages: list = []
    for call in rag_calls:
        passages.extend(call["response"].get("passages") or [])
    merged["passages"] = passages
    merged["returned"] = len(passages)
    return merged


def lab_trend_payload(tool_calls: list[dict]) -> dict | None:
    """The `get_lab_trends` response for this run, or None."""
    for call in tool_calls or []:
        if call.get("name") != "get_lab_trends":
            continue
        response = call.get("response") or {}
        if isinstance(response, dict) and not response.get("error"):
            return response
    return None


def _lab_card(question: str, command: str | None, tool_calls: list[dict],
              evidence_calls: list[dict], driver_question: bool = False) -> dict | None:
    """The trajectory this turn draws, or None."""
    if command != "labs" and not (names_an_analyte(question) or asks_about_labs(question)):
        return None
    own = lab_trend_payload(tool_calls)
    if own is not None:
        return own
    if not driver_question or not names_an_analyte(question):
        return None
    return _trends_for(lab_trend_payload(evidence_calls), analytes_canonical(question))


def _trends_for(payload: dict | None, analytes: tuple[str, ...]) -> dict | None:
    """The payload cut to these panel analytes, or None when it holds none of them."""
    trends = (payload or {}).get("trends")
    if not isinstance(trends, list) or not analytes:
        return None
    wanted = {str(analyte).strip().lower() for analyte in analytes}
    kept = [trend for trend in trends
            if isinstance(trend, dict)
            and str(trend.get("key") or "").strip().lower() in wanted]
    if not kept:
        return None
    return {**payload, "trends": kept, "returned": len(kept)}


def literature_payload(
    tool_calls: list[dict],
    replay_calls: "list[dict] | None" = None,
) -> dict | None:
    """The records this turn's literature searches returned, as ONE payload."""
    calls = literature_calls(tool_calls, replay_calls)
    if not calls:
        return None
    payloads = [(call.get("response") or {}) for call in calls]
    articles = literature_articles(calls)
    if not articles:
        return payloads[0] or None

    merged = {key: value for key, value in payloads[0].items() if key != "error"}
    merged["articles"] = articles
    merged["returned"] = len(articles)
    for call in reversed(calls):
        response = call.get("response") or {}
        query = str(response.get("query")
                    or (call.get("args") or {}).get("query") or "").strip()
        if query:
            merged["query"] = query
            break
    return merged


SCOPE_PATIENT = "patient_chart"
SCOPE_GENERAL = "general_evidence"


def turn_scope(tool_calls: list[dict]) -> str | None:
    """What this turn's evidence was, or None when it rested on nothing."""
    if not tool_calls:
        return None
    for call in tool_calls:
        args = call.get("args") or {}
        if args.get("hadm_id") is not None:
            return SCOPE_PATIENT
    return SCOPE_GENERAL


def _resolve_literature_context(
    answer: str,
    tool_calls: list[dict],
    evidence_calls: list[dict],
    *,
    literature_replay: bool,
    comparators: list[dict] | None,
    thread_literature: list[dict] | None,
    evidence_state: SessionEvidenceState | None,
    fallback_literature: list[dict] | None,
    pmid_numbers: dict[str, int] | None,
) -> tuple[dict[int, str], list[str], int, dict | None, list[dict]]:
    """Resolve PMID mappings, ledger start, literature payload, and allowed published records."""
    reverse_pmid = {
        int(num): str(pmid).strip()
        for pmid, num in (pmid_numbers or {}).items()
        if str(pmid or "").strip() and isinstance(num, int) and not isinstance(num, bool) and num > 0
    }
    cited_numbers_of_records = list(cited_pmids(answer))
    for num in cited_numbers(answer):
        pmid = reverse_pmid.get(num)
        if pmid and pmid not in cited_numbers_of_records:
            cited_numbers_of_records.append(pmid)
    ledger = EvidenceLedger.of(evidence_calls, evidence_state=evidence_state)
    literature = literature_payload(
        tool_calls, evidence_calls if literature_replay else None)
    named_thread_pmids = {str(pmid) for pmid in cited_numbers_of_records}
    thread_records = [
        article for article in thread_literature or []
        if isinstance(article, dict)
        and str(article.get("pmid") or "").strip() in named_thread_pmids
    ]
    allowed_pmids = allowed_literature_pmids(
        tool_calls,
        conversation_calls=evidence_calls if literature_replay else None,
        replay=literature_replay,
        comparators=comparators,
        fallback_literature=fallback_literature,
        thread_literature=thread_literature,
    )
    fallback_records = [
        article for article in fallback_literature or []
        if isinstance(article, dict)
        and str(article.get("pmid") or "").strip() in named_thread_pmids
    ]
    published_records = [
        article for article in _published_records(
            literature, [*thread_records, *fallback_records])
        if str(article.get("pmid") or "").strip() in allowed_pmids
    ]
    return reverse_pmid, cited_numbers_of_records, ledger.literature_start, literature, published_records


def _compute_scope_and_verified(
    answer: str,
    evidence_calls: list[dict],
    record_sources: list[dict],
    literature: dict | None,
    command_payload: dict | None,
    command: str | None,
    context_grounded: bool,
    evidence_state: SessionEvidenceState | None,
    thread_literature: list[dict] | None,
) -> tuple[str | None, bool, dict | None, bool]:
    """Compute turn scope, whether scope was suppressed, drawn literature, and verified flag."""
    scope = turn_scope(evidence_calls)
    if scope == SCOPE_PATIENT and _usable_articles(literature):
        scope = SCOPE_GENERAL

    lab_evidenced = bool((lab_trend_payload(evidence_calls) or {}).get("trends"))
    payload_evidenced = bool(command_payload) and command == "meds"
    estimate_evidenced = (
        _usable_estimate(predict_payload(evidence_calls)) is not None
        or _usable_estimate(getattr(evidence_state, "prediction", None)) is not None
    )
    no_prose = not (answer or "").strip()
    scope_suppressed = (scope == SCOPE_PATIENT and not record_sources
                        and not lab_evidenced and not payload_evidenced
                        and not estimate_evidenced
                        and not context_grounded
                        and not no_prose)
    if scope_suppressed:
        scope = None

    articles = _usable_articles(literature or {})
    draws_literature = bool(articles) or (
        literature is not None and not record_sources and not lab_evidenced
        and not payload_evidenced
    )
    if draws_literature and not articles and thread_literature:
        draws_literature = False
    drawn_literature = literature if draws_literature else None

    grounded_in_record = (
        bool(record_sources) or lab_evidenced or payload_evidenced or estimate_evidenced
        or bool(context_grounded)
    )
    literature_only = draws_literature and not record_sources
    substantive = (not no_prose) or payload_evidenced or estimate_evidenced
    verified = bool(
        grounded_in_record and substantive and not scope_suppressed
        and not literature_only
    )
    return scope, scope_suppressed, drawn_literature, verified


def _assemble_sources_and_references(
    answer: str,
    tool_calls: list[dict],
    canvas: dict,
    shown_sources: list[dict],
    published_records: list[dict],
    published_start: int,
    literature_start: int,
    cited_numbers_of_records: list[str],
    reverse_pmid: dict[int, str],
    citation_map: dict[str, int] | None,
    pmid_numbers: dict[str, int] | None,
) -> tuple[list[dict], dict[str, int], list[dict]]:
    """Assemble final sources, comparator citations on canvas, citation_map, and references."""
    searched_this_turn = bool(literature_calls(tool_calls))
    visible_records = published_records
    if not searched_this_turn and not cited_numbers_of_records:
        visible_records = []
    published_sources = literature_sources(
        visible_records, start=published_start,
        ledger_start=literature_start,
        cited=cited_numbers_of_records,
        pmid_numbers=pmid_numbers)
    sources = shown_sources + published_sources

    comparator_sources, _ = register_comparator_sources(
        canvas, start=len(sources) + 1,
        existing_pmids=[entry.get("pmid") for entry in sources],
        pmid_numbers=pmid_numbers,
    )
    add_comparator_citations(canvas, comparator_sources)
    published = sources + comparator_sources
    resolved_map = (dict(citation_map) if citation_map
                    else {str(n): n for n in cited_numbers(answer) if n not in reverse_pmid})
    for source in published:
        cite = int(source.get("cite") or 0)
        if cite > 0:
            canonical = int(source.get("ledger_position") or cite)
            resolved_map.setdefault(str(cite), canonical)
    references = reference_rows(published)
    return published, resolved_map, references


def compose_presentation(question: str, answer: str,
                         tool_calls: list[dict],
                         command_payload: dict | None = None,
                         command: str | None = None,
                         context_grounded: bool = False,
                         evidence: list[dict] | None = None,
                         *, is_outpatient: bool | None = None,
                         literature_replay: bool = False,
                         citation_map: dict[str, int] | None = None,
                         comparators: list[dict] | None = None,
                         thread_literature: list[dict] | None = None,
                         evidence_state: SessionEvidenceState | None = None,
                         comparison_degraded: bool = False,
                         fallback_literature: list[dict] | None = None,
                         driver_question: bool = False,
                         pmid_numbers: dict[str, int] | None = None) -> dict:
    """The full presentation contract for an already-settled answer (read-only)."""
    intent = intent_sections(question)
    evidence_calls = list(evidence) if evidence is not None else tool_calls
    rag = rag_payload(evidence_calls)
    (
        reverse_pmid,
        cited_numbers_of_records,
        literature_start,
        literature,
        published_records,
    ) = _resolve_literature_context(
        answer,
        tool_calls,
        evidence_calls,
        literature_replay=literature_replay,
        comparators=comparators,
        thread_literature=thread_literature,
        evidence_state=evidence_state,
        fallback_literature=fallback_literature,
        pmid_numbers=pmid_numbers,
    )

    labs = _lab_card(question, command, tool_calls, evidence_calls, driver_question)
    record_sources = resolve_sources(answer, citation_map or {}, rag, intent,
                                     evidence=evidence_calls,
                                     evidence_state=evidence_state,
                                     skip_numbers=set(reverse_pmid))
    if labs is not None and driver_question:
        record_sources = [source for source in record_sources
                          if str(source.get("section") or "") != LAB_SECTION]
    shown_sources = [] if command == "labs" else record_sources
    published_start = max(
        (int(source.get("cite") or 0) for source in shown_sources), default=0) + 1
    narrative = _narrative(answer, shown_sources, literature,
                           literature_start=published_start,
                           records=published_records,
                           pmid_numbers=pmid_numbers)

    scope, scope_suppressed, drawn_literature, verified = _compute_scope_and_verified(
        answer,
        evidence_calls,
        record_sources,
        literature,
        command_payload,
        command,
        context_grounded,
        evidence_state,
        thread_literature,
    )

    canvas = compose_risk_canvas(
        predict_payload(tool_calls),
        rag,
        cite=first_citation(answer),
        sections=intent,
        source=shown_sources[0] if shown_sources else None,
        literature=drawn_literature,
        labs=labs,
        medications=command_payload,
        narrative=narrative,
        comparators=comparators,
        eligible=is_matrix_eligible(is_outpatient=is_outpatient),
        command=command,
        comparison_degraded=comparison_degraded,
    )

    published, resolved_map, references = _assemble_sources_and_references(
        answer,
        tool_calls,
        canvas,
        shown_sources,
        published_records,
        published_start,
        literature_start,
        cited_numbers_of_records,
        reverse_pmid,
        citation_map,
        pmid_numbers,
    )

    return {
        "answer": answer,
        "citation_map": resolved_map,
        "intent_sections": list(intent),
        "sources": published,
        "literature": drawn_literature,
        "verified": verified,
        "scope": scope,
        "scope_suppressed": scope_suppressed,
        "references": references,
        "a2ui": canvas,
    }


def _unavailable_text(section: str) -> str:
    """The deterministic message for a question whose target section the note
    does not have. Never mine the content from unrelated narrative."""
    if section == "discharge_medications":
        return "No discharge medication information is available for this patient."
    return f"No {section.replace('_', ' ')} information is available for this patient."


def resolve_source(passages: list[dict], passage_n: int,
                   sections: tuple[str, ...] = ()) -> dict:
    """Resolve one citation to the passage and section body it supports."""
    if not passages:
        return {"section": "not available",
                "text": _unavailable_text(sections[0] if sections else "")}

    in_range = 1 <= passage_n <= len(passages)
    if in_range:
        cited = passages[passage_n - 1]
    else:
        cited = next((p for p in passages if p.get("section") in sections), None)
        if cited is None and not sections:
            return {"section": "not available",
                    "text": _unavailable_text("")}
        if cited is None:
            return {"section": "not available",
                    "text": _unavailable_text(sections[0])}

    shown_section = str(cited.get("section") or "discharge note")
    section_text = extract_section(cited.get("text", ""), shown_section)
    if sections and shown_section not in sections:
        for sec in sections:
            body = extract_section(cited.get("text", ""), sec)
            if body:
                shown_section, section_text = sec, body
                break

    return {"section": shown_section,
            "text": section_text or cited.get("text", ""),
            "cite_source": str(cited.get("cite_source") or ""),
            "cite_title": str(cited.get("cite_title") or "")}


_LITERATURE_BADGE = "PubMed"


def _surface_components(canvas: dict | None):
    """Every component a composed surface carries, in the order it draws them."""
    for message in (canvas or {}).get("messages") or []:
        if not isinstance(message, dict):
            continue
        update = message.get("updateComponents")
        if not isinstance(update, dict):
            continue
        for component in update.get("components") or []:
            if isinstance(component, dict):
                yield component


def add_comparator_citations(canvas: dict | None, sources: list[dict]) -> None:
    """Give the prose the cohorts it is now allowed to cite."""
    if not sources:
        return
    for component in _surface_components(canvas):
        if component.get("component") != "CitedNarrative":
            continue
        citations = component.setdefault("citations", [])
        known = {int(entry.get("index") or 0) for entry in citations}
        for source in sources:
            index = int(source.get("cite") or 0)
            if not index or index in known:
                continue
            citations.append({
                "index": index,
                "source": str(source.get("subtitle") or ""),
                "title": str(source.get("title") or ""),
                "label": str(source.get("label") or ""),
                "pill_label": str(source.get("pill_label") or ""),
                "kind": "literature",
                "subtitle": str(source.get("subtitle") or ""),
                "authors": str(source.get("authors") or ""),
                "journal_citation": str(source.get("journal_citation") or ""),
                "excerpt": str(source.get("text") or ""),
                **({"pmid": str(source["pmid"])} if source.get("pmid") else {}),
                **({"url": str(source["url"])} if source.get("url") else {}),
            })
            known.add(index)
        return


def _journal_subtitle(journal: str, year: str, authors: str, pmid: str) -> tuple[str, str]:
    """Formatted `(journal_citation, subtitle)` for a literature or comparator source."""
    citation = " ".join(part for part in (
        f"{journal}." if journal else "", f"{year}." if year else "", authors,
    ) if part).strip()
    subtitle = " · ".join(part for part in (citation, f"PMID {pmid}") if part)
    return citation, subtitle


def register_comparator_sources(canvas: dict | None, start: int,
                                existing_pmids=(),
                                pmid_numbers: dict[str, int] | None = None) -> tuple[list[dict], list[dict]]:
    """Give the comparison table's published cohorts a citation identity."""
    sources: list[dict] = []
    references: list[dict] = []
    seen = {str(pmid).strip() for pmid in existing_pmids if str(pmid or "").strip()}
    next_index = start
    for component in _surface_components(canvas):
        if component.get("component") != "ComparativeRiskMatrix":
            continue
        for row in component.get("rows") or []:
            if not isinstance(row, dict):
                continue
            pmid = str(row.get("pmid") or "").strip()
            if not pmid or pmid in seen:
                continue
            seen.add(pmid)
            assigned = (pmid_numbers or {}).get(pmid)
            index = int(assigned) if isinstance(assigned, int) and not isinstance(assigned, bool) and assigned > 0 else next_index
            citation = str(row.get("source") or "").strip() or f"PMID {pmid}"
            label = f"{index} · {citation}"
            url = str(row.get("url") or "").strip() or (
                f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/")
            pill_label = _pill_journal(row.get("journal"),
                                       row.get("journal_abbrev"))
            title = str(row.get("title") or "").strip() or citation
            authors = str(row.get("authors") or "").strip()
            journal = str(row.get("journal") or "").strip()
            year = str(row.get("year") or "").strip()
            journal_citation, subtitle = _journal_subtitle(journal, year, authors, pmid)
            passage = _excerpt(" — ".join(
                part for part in (str(row.get("cohort_summary") or "").strip(),
                                  str(row.get("excerpt") or "").strip())
                if part
            ))
            row["source_index"] = index
            row["source_label"] = label
            sources.append({
                "cite": index,
                "kind": "Literature",
                "badge": _LITERATURE_BADGE,
                "title": title,
                "authors": authors,
                "label": label,
                "pill_label": pill_label,
                "subtitle": subtitle,
                "journal_citation": journal_citation,
                "section": citation,
                "text": passage,
                "tier": str(row.get("evidence_tier") or "").strip(),
                "pmid": pmid,
                "url": url,
            })
            references.append({
                "index": index,
                "source": _LITERATURE_BADGE,
                "title": title,
                "label": label,
                "subtitle": subtitle,
                "authors": authors,
                "excerpt": passage,
                "pmid": pmid,
                "url": url,
            })
            next_index = max(next_index + 1, index + 1)
    return sources, references


def reference_rows(sources: list[dict]) -> list[dict]:
    """Every published source as the row the references drawer draws."""
    rows: list[dict] = []
    for source in sources or []:
        if not isinstance(source, dict):
            continue
        index = source.get("cite")
        if not isinstance(index, int) or isinstance(index, bool):
            continue
        published = source.get("kind") == "Literature"
        if published:
            title = str(source.get("title") or "").strip() or "Published record"
            subtitle = str(source.get("subtitle") or "").strip()
            self_named = _LITERATURE_BADGE
        else:
            title = str(source.get("cite_title") or "").strip() or _section_label(
                source.get("section"))
            subtitle = ""
            self_named = str(source.get("cite_source") or "").strip() or "Discharge note"
        row = {
            "index": index,
            "source": self_named,
            "title": title,
            "label": str(source.get("label") or "").strip() or f"{index} · {title}",
            "excerpt": _excerpt(str(source.get("text") or "")),
        }
        if subtitle:
            row["subtitle"] = subtitle
        for key in ("pmid", "url", "authors", "journal_citation", "year"):
            value = str(source.get(key) or "").strip()
            if value:
                row[key] = value
        rows.append(row)
    return rows


def resolve_sources(answer: str, citation_map: dict[str, int],
                    rag: dict | None, sections: tuple[str, ...],
                    evidence: list[dict] | None = None,
                    *, evidence_state: SessionEvidenceState | None = None,
                    skip_numbers: set[int] | None = None) -> list[dict]:
    """One resolved source per citation number in the (renumbered) answer."""
    if evidence_state is not None:
        passages = evidence_state.ordered_citable_units()
    elif evidence is not None:
        passages = [
            passage for call in evidence
            for passage in citable_passages((call or {}).get("response"))
        ]
    else:
        passages = (rag or {}).get("passages") or []
    if not passages:
        return []
    query = (rag or {}).get("query") or "discharge note"
    skip = skip_numbers or set()
    cites = [n for n in cited_numbers(answer) if n not in skip]
    if not cites:
        return []
    intent = sections if len(cites) == 1 else ()

    mapping = citation_map or None
    resolved: list[dict] = []
    for n in cites:
        if mapping is None:
            position: int | str = n
        elif str(n) in mapping:
            position = mapping[str(n)]
        elif n in mapping:
            position = mapping[n]
        else:
            continue
        resolved.append({"cite": n,
                         **resolve_source(passages, position, intent),
                         "query": query})
    return resolved


def narrative_surface(answer: str, citations: list[dict]) -> dict:
    """The prose, and the evidence its markers point at, as one component."""
    return {"text": answer, "citations": citations}


def note_citations(sources: list[dict], *, answer: str = "") -> list[dict]:
    """One citation per resolved source, keyed by its renumbered marker."""
    citations = []
    for source in sources:
        title = str(source.get("cite_title") or "") or _section_label(
            source.get("section"))
        cite = int(source["cite"])
        citations.append({
            "index": cite,
            "source": str(source.get("cite_source") or "Discharge note"),
            "title": title,
            "label": f"{int(source['cite'])} · {title}",
            "pill_label": _pill_section_label(source.get("section")),
            "kind": "note",
            "excerpt": _focused_note_excerpt(
                str(source.get("text") or ""), _claim_context(answer, cite)),
        })
    return citations


_CITE_SOURCE_CHARS = 24


def _short_source(name: str) -> str:
    """A source name cut back to the marker's budget, at a word boundary."""
    text = " ".join(str(name or "").split())
    if len(text) <= _CITE_SOURCE_CHARS:
        return text
    cut = text[:_CITE_SOURCE_CHARS]
    space = cut.rfind(" ")
    if space > 8:
        cut = cut[:space]
    return cut.rstrip(" ,.;:") + "…"


def _year_of(pub_date: object) -> str:
    """The four-digit year a PubMed date states, or an empty string."""
    for token in str(pub_date or "").replace("-", " ").split():
        if len(token) == 4 and token.isdigit():
            return token
    return ""


_CITE_EXCERPT_CHARS = 2400


def _excerpt(text: object, limit: int = _CITE_EXCERPT_CHARS) -> str:
    """The opening of a text, bounded and marked as an opening."""
    body = " ".join(str(text or "").split())
    if len(body) <= limit or body.endswith("…"):
        return body
    cut = body[:limit]
    stop = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    if stop > limit // 2:
        return cut[: stop + 1]
    space = cut.rfind(" ")
    return (cut[:space] if space > 0 else cut).rstrip(" ,.;:") + "…"


_FOCUSED_EXCERPT_CHARS = 420

_WORD_RE = re.compile(r"[a-z][a-z0-9'-]+")

_EXCERPT_STOPWORDS = frozenset({
    "the", "and", "for", "with", "was", "were", "that", "this", "his", "her",
    "she", "him", "they", "their", "from", "are", "has", "had", "have", "not",
    "but", "which", "who", "whom", "its", "been", "being", "into", "over",
    "after", "before", "during", "than", "then", "also", "per", "all", "any",
    "one", "two", "three", "day", "days", "patient", "patients", "noted",
})


def _content_words(text: object) -> set[str]:
    """The topic words in a clause: lower-cased, plural-folded, stopwords removed."""
    words: set[str] = set()
    for match in _WORD_RE.finditer(str(text or "").lower()):
        word = match.group(0)
        if len(word) < 4 or word in _EXCERPT_STOPWORDS:
            continue
        words.add(word[:-1] if word.endswith("s") and len(word) > 4 else word)
    return words


def _claim_context(answer: str, cite: int) -> str:
    """The sentence a marker closes on, for the number it shows."""
    text = str(answer or "")
    if not text or "^[" not in text:
        return ""
    end = -1
    for match in MARKER_PATTERN.finditer(text):
        body = match.group(1).strip()
        if body.isdigit() and int(body) == cite:
            end = match.start()
    if end <= 0:
        return ""
    start = 0
    for boundary in (". ", "? ", "! ", "\n"):
        found = text.rfind(boundary, 0, end)
        if found != -1:
            start = max(start, found + len(boundary))
    return " ".join(text[start:end].split())[:600]


def _focused_note_excerpt(section_text: str, claim_context: str = "",
                          max_chars: int = _FOCUSED_EXCERPT_CHARS) -> str:
    """The part of a cited note section the claim was read from, bounded."""
    body = " ".join(str(section_text or "").split())
    if not body:
        return ""
    if len(body) <= max_chars:
        return body
    sentences = split_sentences(body)
    wanted = _content_words(claim_context)
    if wanted and sentences:
        scores = [len(wanted & _content_words(sentence)) for sentence in sentences]
        best = max(range(len(sentences)), key=lambda index: (scores[index], -index))
        if scores[best] > 0:
            low = high = best
            chosen = sentences[best]
            budget = max(max_chars - 4, 1)
            for candidate in (best - 1, best + 1, best - 2, best + 2):
                if not 0 <= candidate < len(sentences):
                    continue
                joined = " ".join(sentences[min(low, candidate):max(high, candidate) + 1])
                if len(joined) > budget:
                    continue
                low, high, chosen = min(low, candidate), max(high, candidate), joined
            if len(chosen) > max_chars:
                chosen = _excerpt(chosen, max_chars)
            else:
                chosen = ("… " if low > 0 else "") + chosen + (
                    " …" if high < len(sentences) - 1 else "")
            return chosen
    return _excerpt(body, max_chars)


def _article_record(article: dict, index: int) -> dict:
    """One published record, in the shape every other citable source already has."""
    journal = str(article.get("journal") or "").strip()
    journal_abbrev = str(article.get("journal_abbrev") or "").strip()
    year = _year_of(article.get("pub_date"))
    authors = str(article.get("authors") or "").strip()
    pmid = str(article.get("pmid") or "").strip()
    title = str(article.get("title") or "Untitled record").strip()
    journal_citation, subtitle = _journal_subtitle(journal, year, authors, pmid)
    label = f"{index} · " + " · ".join(part for part in (
        _short_source(journal) or "PubMed", year) if part)
    pill_label = _pill_journal(journal, journal_abbrev)
    return {
        "index": index,
        "kind": "Literature",
        "badge": _LITERATURE_BADGE,
        "title": title,
        "journal": journal,
        "journal_abbrev": journal_abbrev,
        "year": year,
        "authors": authors,
        "label": label,
        "pill_label": pill_label,
        "subtitle": subtitle,
        "journal_citation": journal_citation,
        "text": _excerpt(article.get("abstract")),
        "pmid": pmid,
        "url": str(article.get("url") or "").strip() or (
            f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""),
    }


def literature_citations(articles: list[dict], start: int = 1,
                         *, pmid_numbers: dict[str, int] | None = None) -> list[dict]:
    """One citation per retrieved article, shaped like every other citation."""
    citations = []
    for offset, article in enumerate(articles):
        pmid = str(article.get("pmid") or "").strip()
        assigned = (pmid_numbers or {}).get(pmid)
        position = int(assigned) if isinstance(assigned, int) and not isinstance(assigned, bool) and assigned > 0 else start + offset
        record = _article_record(article, position)
        citation = {
            "index": record["index"],
            "source": record["subtitle"],
            "title": record["title"],
            "label": record["label"],
            "pill_label": record["pill_label"],
            "kind": "literature",
            "subtitle": record["subtitle"],
            "authors": record["authors"],
            "journal_citation": record["journal_citation"],
            "excerpt": record["text"],
        }
        if record["pmid"]:
            citation["pmid"] = record["pmid"]
        if record["url"]:
            citation["url"] = record["url"]
        citations.append(citation)
    return citations


def literature_sources(articles: list[dict], start: int = 1,
                       *, cited: list[str] | None = None,
                       ledger_start: int | None = None,
                       pmid_numbers: dict[str, int] | None = None) -> list[dict]:
    """The retrieved records as `sources` entries, numbered from `start`."""
    wanted = {str(pmid) for pmid in cited or ()}
    sources = []
    for offset, article in enumerate(articles):
        pmid = str((article or {}).get("pmid") or "").strip()
        if wanted and pmid not in wanted:
            continue
        assigned = (pmid_numbers or {}).get(pmid)
        number = int(assigned) if isinstance(assigned, int) and not isinstance(assigned, bool) and assigned > 0 else start + offset
        record = _article_record(article, number)
        sources.append({
            "cite": record["index"],
            **({"ledger_position": ledger_start + offset}
               if ledger_start is not None else {}),
            "kind": record["kind"],
            "badge": record["badge"],
            "title": record["title"],
            "authors": record["authors"],
            "journal": record["journal"],
            "year": record["year"],
            "label": record["label"],
            "subtitle": record["subtitle"],
            "journal_citation": record["journal_citation"],
            "section": " · ".join(part for part in (record["journal"], record["year"])
                                  if part) or record["badge"],
            "text": record["text"],
            "tier": "",
            "pmid": record["pmid"],
            "url": record["url"],
        })
    return sources


def _narrative(answer: str, sources: list[dict], literature: dict | None,
               *, literature_start: int = 1,
               records: list[dict] | None = None,
               pmid_numbers: dict[str, int] | None = None) -> dict | None:
    """The narrative surface for this answer, or None when there is no prose."""
    if not answer.strip():
        return None
    notes = note_citations(sources, answer=answer)
    articles = _usable_articles(literature or {}) if records is None else records
    if not articles:
        return narrative_surface(answer, notes)
    return narrative_surface(
        answer, notes + literature_citations(articles, start=literature_start, pmid_numbers=pmid_numbers))


def _published_records(literature: dict | None,
                       thread_articles: list[dict] | None) -> list[dict]:
    """This turn's published records and the thread's, once each, in one array."""
    records: list[dict] = []
    seen: set[str] = set()
    for article in [*_usable_articles(literature or {}), *(thread_articles or [])]:
        if not isinstance(article, dict):
            continue
        pmid = str(article.get("pmid") or "").strip()
        if not pmid or pmid in seen:
            continue
        seen.add(pmid)
        records.append({
            field: article.get(field) if isinstance(article.get(field), str) else ""
            for field in _LITERATURE_FIELDS
        })
    return records
