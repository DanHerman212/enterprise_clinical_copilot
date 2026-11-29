"""The feature-source seam."""

from typing import Protocol, runtime_checkable

FeatureRow = dict[str, float | None]


@runtime_checkable
class FeatureSource(Protocol):
    """Fetches one admission's model features."""

    def fetch(self, hadm_id: int) -> FeatureRow:
        ...

    def fetch_profile(self, hadm_id: int) -> dict[str, str]:
        """The same row, read back as words rather than as a model vector."""
        ...

    def exists(self, hadm_id: int) -> bool:
        """Whether this admission is in the source at all."""
        ...


def to_vector(row: FeatureRow, feature_order: list[str]) -> list[float | None]:
    """Order a feature dict into the array the endpoint expects."""
    return [row.get(col) for col in feature_order]


def to_instance(row: FeatureRow, feature_order: list[str]) -> dict[str, float | None]:
    """Name the values ``to_vector`` orders positionally."""
    return {col: row.get(col) for col in feature_order}
