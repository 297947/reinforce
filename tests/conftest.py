"""Shared paths for Phase 0-7 tests."""

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
LEGACY_CONFIG = REPOSITORY_ROOT / "config" / "acbr_siqn" / "baseline_legacy.json"
PHASE1_CONFIG = REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase1_single_ego.json"
PHASE2_CONFIG = REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase2_safety_iqn.json"
PHASE3_CONFIG = REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase3_open_set_belief.json"
PHASE4_CONFIG = REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase4_short_term_risk.json"
PHASE5_CONFIG = REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase5_safety_colregs.json"
PHASE6_CONFIG = REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase6_action_conditioned.json"
PHASE7_CONFIG = REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase7_training_evaluation.json"
PHASE7_EXPERIMENT_CONFIG = (
    REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase7_experiment_smoke.json"
)
PHASE7_RESEARCH_CONFIG = (
    REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase7_research_template.json"
)
PHASE7_NO_BELIEF_CONFIG = (
    REPOSITORY_ROOT / "config" / "acbr_siqn" / "phase7_research_no_belief.json"
)
