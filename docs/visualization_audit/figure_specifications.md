# Figure specifications

1. **Encounter geometry:** ownship and target actual histories, obstacles,
   event/action markers when recorded. Suitable for a canonical case study.
2. **Belief evolution:** six posterior modes, switch probability, UNKNOWN
   response, and truth markers only for explicitly oracle evaluation traces.
3. **Risk matrix:** 3×5 action semantics, short/long CVaR, collision probability
   and the three safe masks. Never recompute risk in the figure layer.
4. **Causal-chain evidence:** presence/absence of trace-backed behavior,
   belief, prediction, risk, gate, and action layers.
5. **Episode dashboard:** runtime/diagnostic view combining map, belief, risk,
   and separated reward/safety signals.

All static exports share coordinate and semantic conventions and carry a
metadata sidecar.
