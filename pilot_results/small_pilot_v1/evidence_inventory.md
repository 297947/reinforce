# Evidence inventory before the 5,000-step pilot

| Artifact | Saved | Suitable for paper table? | Suitable for visualization? |
|---|---:|---:|---:|
| 200-step replay coverage | yes | no; diagnostic only | aggregate coverage only |
| 200-step per-transition data | not available; the old runner did not export it | no | no |
| residual artifact certification | yes | implementation/audit evidence | artifact diagnostics |
| RL smoke checkpoint and reports | yes | no; engineering evidence | limited debugging plots |
| 5,000-step replay/risk CSVs | will be exported by the updated runner | potentially, after 3-seed evaluation | yes |

The 200-step snapshot is intentionally kept separate because it used the
pre-curriculum-fix configuration and observed only `CV`. It must not be merged
with the corrected pilot results.

For a paper comparison table, wait for the full model and ablations to report
mean plus standard deviation or confidence interval across all configured
seeds, with the same frozen scenario manifest and checkpoint identifiers.
