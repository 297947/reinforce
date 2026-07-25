"""Central visual semantics for runtime and paper figures."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    actual: str = "#1f2937"
    predicted: str = "#2563eb"
    uncertainty: str = "#93c5fd"
    safe: str = "#15803d"
    danger: str = "#b91c1c"
    unknown: str = "#7c3aed"
    selected: str = "#d97706"
    rejected: str = "#6b7280"
    obstacle: str = "#374151"
    grid: str = "#d1d5db"

    def mpl_rc(self) -> dict[str, object]:
        return {"font.family": "DejaVu Sans", "font.size": 9,
                "axes.titlesize": 10, "axes.labelsize": 9,
                "axes.grid": True, "grid.color": self.grid,
                "grid.linewidth": 0.5, "grid.alpha": 0.55,
                "figure.dpi": 120, "savefig.bbox": "tight"}


DEFAULT_THEME = Theme()
