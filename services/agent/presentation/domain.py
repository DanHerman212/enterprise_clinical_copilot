"""Display vocabulary for the presentation layer — and nothing clinical."""

RISK_DECIMALS = 2


def display_probability(value):
    """The risk score at the precision it is displayed and described at."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(float(value), RISK_DECIMALS)


from shared.labels import FEATURE_LABELS, humanize, label_for  # noqa: E402  (re-export)


def is_matrix_eligible(*, is_outpatient: bool | None = None) -> bool:
    """Whether a cohort comparison can describe this record at all."""
    return is_outpatient is not True


_LITERATURE_FIELDS = ("pmid", "title", "journal", "pub_date", "authors", "abstract", "url")


def _usable_articles(literature) -> list[dict]:
    """The articles from a literature payload, each shaped for the canvas."""
    if not isinstance(literature, dict):
        return []
    articles = literature.get("articles")
    if not isinstance(articles, list):
        return []
    usable = []
    for article in articles:
        if not isinstance(article, dict) or not article.get("pmid"):
            continue
        usable.append({
            field: article.get(field) if isinstance(article.get(field), str) else ""
            for field in _LITERATURE_FIELDS
        })
    return usable
