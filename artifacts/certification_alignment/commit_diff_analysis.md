# Commit diff analysis

Certification commit: `7b64ea11b30b919b708a37a4dd9ef9eed8013d8b`

Active commit: `afeb8540d2ba08ac865f8b765363744430ac61f1`

The diff is not visualization-only. `phase7_runner.py` changes decision evidence, replay transition fields, and checkpoint optimizer restoration; `trainer.py` changes optimizer ownership and update semantics. These files enter formal training/checkpoint behavior, so Path A is not admissible.

The residual feature schema, action mapping, residual model state, and belief transition implementation are unchanged between the two commits as far as the persisted v1 artifact contract shows. Therefore Path B requires strict re-certification of the same weights but does not require residual retraining.
