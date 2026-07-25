# Final Pilot A admission

## PASS：允许进入 Pilot A

认证对齐与准入恢复已完成。Pilot A 本身未启动。

## Required answers

1. **Commit diff**: `7b64ea11b30b919b708a37a4dd9ef9eed8013d8b → afeb8540d2ba08ac865f8b765363744430ac61f1`. The detailed file list is in `commit_diff_files.csv`; the important formal-path changes are Phase 7 runner evidence/checkpoint restoration, replay transition fields, and separate task/safety optimizers.
2. **Formal strategy path**: the diff is not visualization-only and does enter formal training/checkpoint infrastructure. This is why Path B was selected.
3. **Certification path**: complete re-certification in a new artifact directory, `artifacts/action_conditioned_residual/v2/`. The original v1 artifact and v1 certification remain unchanged.
4. **Residual retraining**: no. The persisted model bytes, state_dict keys, shapes, dtypes, feature count/order, normalization, mode mapping, and action mapping were unchanged. The same weights were strictly reloaded and fully re-certified for the active commit.
5. **Artifact byte hash**: v1 model SHA256 and v2 model SHA256 are both `8a8223d4ee0b08ca74d6f7bec6acae0897737dd80f852c8e762d45fae44086c0`. The v1 artifact SHA256-file hash remains `2a66d72c674e7c519c8dca5aeb2d9353dc1aec7677907e73cfceabc798c7f515`; v2 has a new binding hash `0f7a0b5b36c6dfa02b301c60ca7b111e22d899f1e56670845ff224a4780b32c8` because its commit binding is new.
6. **Input schema**: unchanged; feature schema version 2 and 34 features remain identical.
7. **Model structure**: unchanged; strict state_dict key/shape/dtype and parameter contract passed.
8. **Legal current certification**: yes. `v2/git_commit.txt` binds the active commit `afeb8540d2ba08ac865f8b765363744430ac61f1`, and `v2/certifications/` contains the new certification record.
9. **Authentication bypass**: none. No check was disabled, no `skip-verification` or force-load path was added, and v1 was not edited.
10. **Scenario manifest**: `config/scenarios/phase7_pilot_a_manifest.json`; SHA256 `ecb899810a5e3a8ade74c499bad691c9646a081f59a94338aa4a74608321a051`. The same hash is now used in trace and Figure metadata.
11. **Stepwise trace equivalence**: PASS. Four steps were compared field-by-field for observation state, belief, risk vectors, safe masks, COLREGs outputs, actions/commands, rewards/costs, termination, and environment RNG state hashes.
12. **Smoke**: PASS using the new v2 artifact. Output: `artifacts/certification_alignment/smoke_results`; pytest and mathematical-audit subprocesses both returned 0.
13. **Full pytest**: `126 passed`.
14. **F01–F30/C01–C09**: mathematical and causal audit PASS.
15. **Pilot A permission**: allowed, but not automatically executed in this task.

## Evidence files

- `pre_alignment_state.json` and `.md`
- `commit_diff_files.csv` and `commit_diff_analysis.md`
- `certification_path_decision.md`
- `artifact_integrity_report.json` and `.md`
- `scenario_manifest_assessment.md`
- `stepwise_trace_on_off.json` and `.md`
- `smoke_results/`
- `mathematical_audit_results.txt` should be retained from the explicit audit command output
- `frozen_hashes.json`

## Boundary

This restores only Pilot A admission. It does not establish navigation or
safety performance superiority, and it does not authorize Pilot B, Pilot C,
Pilot D, or formal paper training.

The next authorized command, if explicitly requested, is:

```powershell
.\.venv\Scripts\python.exe scripts\run_small_pilot.py --phase A --replay-steps 5000
```
