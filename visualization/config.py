"""Presentation-only visualization configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class VisualizationConfig:
    enabled: bool = True
    mode: str = "runtime"
    language: str = "en"
    theme: str = "paper"
    show_current_field: bool = False
    show_prediction_samples: bool = True
    max_prediction_samples: int = 30
    show_candidate_actions: str = "selected_and_rejected"
    export_svg: bool = True
    export_pdf: bool = True
    export_png: bool = True
    png_dpi: int = 600
