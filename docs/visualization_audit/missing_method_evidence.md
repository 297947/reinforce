# Missing method evidence before this refactor

The prior visualizer did not expose:

* six-mode open-set posterior, UNKNOWN probability, entropy, duration, or switch probability;
* action-conditioned future mode/trajectory predictions;
* per-candidate short-horizon risk distribution, DCPA/TCPA, or collision probability;
* `A_H`, `A_L`, and `A_safe` as an explicit intersection;
* COLREGs encounter/role/phase and rule ranking inside the safe set;
* requested/resolved/executed action alignment;
* a trace-backed behavior-change-to-action causal chain.

The new package can display these fields only when they are present in the
formal decision output. Missing layers remain `not_available`; no synthetic
curves or inferred truth are generated.
