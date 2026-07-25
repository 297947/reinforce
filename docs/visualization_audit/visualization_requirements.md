# Visualization requirements mapping

| Requirement | Data source | New surface | Status |
|---|---|---|---|
| one ownship / multiple independent targets | `SceneObservation` | runtime renderer, encounter figure | implemented |
| belief and UNKNOWN response | `ManeuverBelief` | dashboard, Figure 3 | implemented when enabled |
| candidate action risk and safe sets | `Phase5Decision` / `ShortTermRiskEstimate` / gate | dashboard, Figure 4 | implemented |
| COLREGs ordering | `Phase5Decision` contexts/scores/gate | trace/dashboard fields | recorded; dedicated ranking panel pending |
| requested/resolved/executed command | `ActionDecision` + `StepResult.info` | trace schema/recorder | recorded; command visualization pending |
| complete causal chain | archived trace fields | Figure 5 | implemented as availability evidence |
| PDF/SVG/PNG + metadata | trace/config/git | `export_utils` | implemented |
| animation | archived trace | frame renderer | frames implemented; MP4/GIF encoding not enabled by default |
