# ACBR-SIQN Formal Method Specification

## 1. Purpose

This document is the mathematical source of truth for the ACBR-SIQN implementation.

A module is not considered correctly implemented merely because a similarly named class or function exists. Conformance requires:

1. Mathematical equivalence to the formulas in this document.
2. Presence in the actual training or inference execution path.
3. Independent numerical verification.
4. Expected causal behavior in controlled scenarios.

Equivalent numerical implementations are allowed, including log-domain calculations, Cholesky decomposition, vectorization, batching, and library distribution functions, provided that mathematical equivalence is demonstrated.

---

# 2. Notation

Indices:

* (t): current decision time;
* (i): target-vessel index;
* (m,n): maneuver-mode indices;
* (a): candidate ownship action;
* (k): future prediction step;
* (\ell): Monte Carlo scenario index.

Maneuver-mode set:

[
\mathcal M=
{
CV,
CA^+,
CA^-,
CT_L,
CT_R,
U
}.
]

The unknown mode (U) is a probabilistic filtering mode, not merely a future random-motion generator.

---

# F01. Nominal-mode innovation likelihood

For nominal mode (m\neq U), define innovation:

[
e_{i,t}^{m}
===========

## y_{i,t}

\hat y_{i,t}^{m}.
]

Innovation covariance:

[
S_{i,t}^{m}.
]

The nominal-mode likelihood is:

[
\Lambda_{i,t}^{m}
=================

\mathcal N
\left(
e_{i,t}^{m};
0,
S_{i,t}^{m}
\right).
]

A numerically stable implementation should compute:

[
\log\Lambda_{i,t}^{m}
=====================

-\frac{1}{2}
\left[
d\log(2\pi)
+
\log|S_{i,t}^{m}|
+
(e_{i,t}^{m})^\top
(S_{i,t}^{m})^{-1}
e_{i,t}^{m}
\right].
]

Requirements:

* (S_{i,t}^{m}) must be symmetric positive definite or regularized.
* Matrix inversion may be replaced by a linear solve.
* Likelihood must be finite for valid observations.
* Each nominal mode must have its own predicted state or innovation model.

---

# F02. Unknown-mode Student-t likelihood

For unknown mode (U), the innovation likelihood is a multivariate Student-t distribution:

[
\Lambda_{i,t}^{U}
=================

\operatorname{StudentT}*{\nu_U}
\left(
e*{i,t}^{U};
0,
S_U
\right).
]

For innovation dimension (d), an accepted log-density parameterization is:

[
\begin{aligned}
\log\Lambda_{i,t}^{U}
=&
\log\Gamma
\left(
\frac{\nu_U+d}{2}
\right)
-------

\log\Gamma
\left(
\frac{\nu_U}{2}
\right)\
&
-\frac{1}{2}
\left[
d\log(\nu_U\pi)
+
\log|S_U|
\right]\
&
-\frac{\nu_U+d}{2}
\log
\left[
1+
\frac{
(e_{i,t}^{U})^\top
S_U^{-1}
e_{i,t}^{U}
}{
\nu_U
}
\right].
\end{aligned}
]

Equivalent library implementations are accepted if their scale-matrix convention is documented.

Required property:

For sufficiently large residual magnitude, the Student-t likelihood must decay more slowly than a nominal Gaussian likelihood with comparable central scale.

The UNKNOWN probability must be obtained from Bayesian posterior normalization. It must not be directly assigned from:

* a residual threshold;
* a manually selected constant;
* a sigmoid anomaly score;
* a random number.

---

# F03. Duration-aware prior-mode propagation

Let (d_{i,t-1}) be the current mode duration.

The base transition probability is:

[
\Pi_{nm}^{0}(d_{i,t-1})
=======================

P
\left(
z_{i,t}=m
\mid
z_{i,t-1}=n,
d_{i,t-1}
\right).
]

The prior mode probability is:

[
\bar b_{i,t}(m)
===============

\sum_{n\in\mathcal M}
\Pi_{nm}^{0}(d_{i,t-1})
b_{i,t-1}(n).
]

The exact duration model may be implemented using:

* a duration-indexed transition table;
* a hazard function;
* a parametric dwell-time distribution;
* an equivalent semi-Markov transition mechanism.

However, when duration awareness is enabled:

[
\Pi^0(d_1)\neq\Pi^0(d_2)
]

must hold for at least some valid (d_1\neq d_2).

Merely storing `mode_duration` without using it in transition computation is non-conformant.

---

# F04. Bayesian mode-posterior update

The posterior mode probability is:

[
b_{i,t}(m)
==========

\frac{
\Lambda_{i,t}^{m}
\bar b_{i,t}(m)
}{
\sum_{j\in\mathcal M}
\Lambda_{i,t}^{j}
\bar b_{i,t}(j)
}.
]

A log-domain implementation is recommended:

[
\log\tilde b_{i,t}(m)
=====================

\log\Lambda_{i,t}^{m}
+
\log\bar b_{i,t}(m),
]

[
b_{i,t}
=======

\operatorname{Softmax}
\left(
\log\tilde b_{i,t}
\right).
]

Required invariants:

[
b_{i,t}(m)\geq0,
]

[
\sum_{m\in\mathcal M}b_{i,t}(m)=1.
]

No posterior probability may be overwritten after normalization except for documented numerical clipping followed by renormalization.

---

# F05. Adjacent-mode joint posterior and switch probability

The adjacent-mode joint posterior is:

[
\xi_{i,t}(n,m)
==============

\frac{
b_{i,t-1}(n)
\Pi_{nm}^{0}(d_{i,t-1})
\Lambda_{i,t}^{m}
}{
\sum_{p,q}
b_{i,t-1}(p)
\Pi_{pq}^{0}(d_{i,t-1})
\Lambda_{i,t}^{q}
}.
]

The maneuver-switch probability is:

[
q_{i,t}
=======

1-
\sum_{m\in\mathcal M}
\xi_{i,t}(m,m).
]

Requirements:

* (q_{i,t}\in[0,1]).
* (q_{i,t}) must be derived from (\xi_{i,t}).
* It must not be a separately trained classifier output.
* It must not be a thresholded innovation score.
* It must not be interpreted as COLREGs non-compliance probability.

---

# F06. Belief summary

For every target vessel:

[
\mathcal B_{i,t}
================

[
b_{i,t},
b_{i,t}(U),
q_{i,t},
\mathcal H(b_{i,t}),
\bar\mu_{i,t},
\bar\Sigma_{i,t},
d_{i,t}
].
]

Entropy is:

[
\mathcal H(b_{i,t})
===================

-\sum_{m\in\mathcal M}
b_{i,t}(m)
\log b_{i,t}(m).
]

Mixture mean is:

[
\bar\mu_{i,t}
=============

\sum_m
b_{i,t}(m)\mu_{i,t}^{m}.
]

Mixture covariance is:

[
\bar\Sigma_{i,t}
================

\sum_m
b_{i,t}(m)
\left[
\Sigma_{i,t}^{m}
+
(\mu_{i,t}^{m}-\bar\mu_{i,t})
(\mu_{i,t}^{m}-\bar\mu_{i,t})^\top
\right].
]

---

# F07. Candidate-ownship trajectory

For every candidate action (a\in\mathcal A), where:

[
|\mathcal A|=15,
]

roll out:

[
X_o^{(a)}
=========

{
x_{o,t+1}^{(a)},
\ldots,
x_{o,t+H}^{(a)}
}.
]

The fifteen actions are:

[
3\text{ speed commands}
\times
5\text{ yaw-rate commands}.
]

Every action must produce a physically executable trajectory under the same ownship dynamics used by the environment or a documented prediction approximation.

---

# F08. Action-conditioned interaction features

For target (i), prediction step (k), and action (a):

[
\phi_{i,k}^{(a)}
================

[
DCPA_{i,k}^{(a)},
TCPA_{i,k}^{(a)},
\beta_{i,k}^{(a)},
c_{i,k}^{enc},
r_{i,k}^{resp},
\sigma_{i,k}^{phase},
\Delta u^{(a)},
r^{cmd,(a)}
].
]

The values must be recomputed using the candidate ownship trajectory (X_o^{(a)}).

Using the current DCPA or TCPA unchanged for every candidate action is non-conformant.

---

# F09. Action-conditioned future-mode transition

The future mode-transition probability is:

[
\Pi_{nm,k}^{(a)}
================

\operatorname{Softmax}*m
\left[
\log\Pi*{nm}^{0}(d_{i,k})
+
\Delta_{\theta,nm}
\left(
\phi_{i,k}^{(a)}
\right)
\right].
]

The residual may be bounded using an equivalent implementation such as:

[
\Delta_\theta
=============

\Delta_{\max}
\tanh
\left(
f_\theta(\phi)
\right).
]

Requirements:

* The softmax must be applied across destination mode (m).
* Every transition row must sum to one.
* Candidate action or candidate-action-derived features must affect (\Delta_\theta).
* When action-conditioned transition is disabled:

[
\Delta_\theta=0
]

or an exactly equivalent bypass must be used.

Transition regularization is:

[
\mathcal L_\Pi
==============

D_{\mathrm{KL}}
\left(
\Pi_\theta^{(a)}
|
\Pi^0
\right).
]

A reverse-KL implementation is not automatically equivalent and must be explicitly justified if used.

---

# F10. Future mode-sequence propagation

For every target, action, scenario and prediction step:

[
z_{i,k+1}^{(\ell,a)}
\sim
\operatorname{Categorical}
\left(
\Pi_{z_{i,k},:,k}^{(a)}
\right).
]

The target state is propagated by:

[
x_{i,k+1}^{(\ell,a)}
\sim
p
\left(
x_{i,k+1}
\mid
x_{i,k}^{(\ell,a)},
z_{i,k+1}^{(\ell,a)}
\right).
]

This sampling must occur at every prediction step.

The following implementation is non-conformant:

[
z_{i,t+1}=z_{i,t+2}=\cdots=z_{i,t+H}.
]

The resulting conditional distribution is:

[
p_i
\left(
X_i,Z_i
\mid
\mathcal B_{i,t},
X_o^{(a)},
E_{i,t}
\right).
]

---

# F11. Asymmetric ship-domain distance

Transform the relative target position into the relevant local vessel frame:

[
(\Delta x_{i,k}^{loc},\Delta y_{i,k}^{loc}).
]

Select longitudinal radius:

[
R_x=
\begin{cases}
R_{\mathrm{fore}},
&
\Delta x_{i,k}^{loc}\geq0,\
R_{\mathrm{aft}},
&
\Delta x_{i,k}^{loc}<0.
\end{cases}
]

Select transverse radius:

[
R_y=
\begin{cases}
R_{\mathrm{starboard}},
&
\Delta y_{i,k}^{loc}\geq0,\
R_{\mathrm{port}},
&
\Delta y_{i,k}^{loc}<0.
\end{cases}
]

Normalized ship-domain distance:

[
d_{i,k}^{dom}(a,\ell)
=====================

\sqrt{
\left(
\frac{\Delta x_{i,k}^{loc}}{R_x}
\right)^2
+
\left(
\frac{\Delta y_{i,k}^{loc}}{R_y}
\right)^2
}.
]

The four radii must be independently configurable.

A symmetric circular distance is not mathematically equivalent.

---

# F12. Single-target short-horizon risk

For target (i):

[
\ell_{i,k}^{(\ell,a)}
=====================

\lambda_{dom}
\left[
1-d_{i,k}^{dom}(a,\ell)
\right]*+^2
+
\lambda*{hit}
I_{i,k}^{hull}(a,\ell).
]

Here:

[
[x]_+=\max(x,0).
]

Required properties:

* Domain cost is zero when (d^{dom}\geq1).
* Domain cost increases as (d^{dom}) decreases below one.
* Hull overlap produces positive collision cost.

---

# F13. Multi-target risk aggregation

For all target vessels:

[
c_{dyn,k}^{(\ell)}(a)
=====================

\frac{1}{\eta}
\log
\sum_{i=1}^{N}
\exp
\left(
\eta
\ell_{i,k}^{(\ell,a)}
\right).
]

A numerically stable log-sum-exp implementation is required.

Replacing this expression with a mean or simple sum is not mathematically equivalent.

A hard maximum may only be used as an explicitly named ablation.

---

# F14. Static-obstacle risk

Static-obstacle cost is:

[
c_{sta,k}(a)
============

\lambda_{sta}
\left[
1-
\frac{
d_{sta,k}^{min}(a)
}{
d_{sta}^{safe}
}
\right]_+^2.
]

Required property:

[
d_{sta,k}^{min}\geq d_{sta}^{safe}
\quad\Longrightarrow\quad
c_{sta,k}=0.
]

---

# F15. Short-horizon scenario cost distribution

For future scenario (\ell):

[
g_{t,H}^{(\ell)}(a)
===================

\sum_{k=1}^{H}
\gamma_p^{k-1}
\left[
c_{dyn,k}^{(\ell)}(a)
+
c_{sta,k}(a)
\right].
]

For each action:

[
G_{t,H}(a)
==========

\left{
g_{t,H}^{(1)}(a),
\ldots,
g_{t,H}^{(L)}(a)
\right}.
]

The implementation must preserve an independent scenario-cost distribution for every candidate action.

Expected tensor organization may be either:

```text
[batch, action, scenario]
```

or:

```text
[batch, scenario, action]
```

but the convention must be documented and tested.

---

# F16. Short-horizon upper-tail CVaR

For a cost random variable (G), upper-tail CVaR is:

[
R_H(s_t,a)
==========

\operatorname{CVaR}*{\beta_H}^{+}
\left[
G*{t,H}(a)
\right].
]

In quantile form:

[
\operatorname{CVaR}_{\beta}^{+}(G)
==================================

\frac{1}{1-\beta}
\int_{\beta}^{1}
F_G^{-1}(\tau),d\tau.
]

For empirical samples, an accepted implementation averages the highest-cost tail, with documented interpolation when the tail size is non-integer.

The implementation must not average the lowest-cost samples.

---

# F17. Predicted collision probability

For candidate action (a):

[
P_{\mathrm{col}}^H(s_t,a)
=========================

\frac{1}{L}
\sum_{\ell=1}^{L}
I_{\mathrm{col}}^{(\ell,a)}.
]

The indicator is one if any hull collision occurs within the prediction horizon for scenario (\ell).

---

# F18. Navigation reward

Navigation reward is:

[
r_t^{nav}
=========

w_p r_t^{progress}
+
w_g r_t^{goal}
--------------

## w_t c_t^{time}

## w_e c_t^{energy}

w_s c_t^{smooth}.
]

Progress term:

[
r_t^{progress}
==============

\frac{
d_t^{goal}-d_{t+1}^{goal}
}{
d_{\mathrm{scale}}
}.
]

Smoothness term:

[
c_t^{smooth}
============

|a_t-a_{t-1}|^2
]

or a documented equivalent using physical command differences.

Navigation reward must not contain:

* collision cost;
* ship-domain cost;
* CPA safety cost;
* COLREGs violation cost.

---

# F19. Actual one-step safety cost

The realized one-step safety cost is:

[
c_t^{real}
==========

\lambda_{col}I_t^{collision}
+
\lambda_{dom}
\left[
1-d_t^{dom,min}
\right]*+^2
+
\lambda*{CPA}c_t^{CPA}.
]

CPA term:

[
c_t^{CPA}
=========

I(0<TCPA_t<T_{\max})
\left[
1-
\frac{DCPA_t}{DCPA_{\mathrm{safe}}}
\right]_+^2.
]

This cost must be computed from the actual transition:

[
(s_t,a_t,s_{t+1}).
]

Strict prohibition:

[
c_t^{real}
\neq
G_{t,H}(a_t),
]

[
c_t^{real}
\neq
R_H(s_t,a_t).
]

Changing prediction horizon (H) must not alter the actual one-step safety cost for an identical realized transition.

---

# F20. Task Dueling Double DQN

The task head estimates scalar action values:

[
Q_R(s,a)
========

V_R(s)
+
A_R(s,a)
--------

\frac{1}{|\mathcal A|}
\sum_{a'}A_R(s,a').
]

Double-DQN target:

[
a_{t+1}^{R}
===========

\arg\max_{a'}
Q_R(s_{t+1},a';\theta),
]

[
Y_R
===

r_t^{nav}
+
\gamma_R(1-d_t)
Q_R^{-}
\left(
s_{t+1},
a_{t+1}^{R};
\theta^{-}
\right).
]

Task loss:

[
\mathcal L_R
============

\operatorname{Huber}
\left(
Y_R-Q_R(s_t,a_t)
\right).
]

The task head must output:

[
[B,|\mathcal A|].
]

It must not output a task-return quantile distribution.

---

# F21. Safety-cost IQN Bellman equation

The safety head estimates:

[
Z_C(s_t,a_t;\tau).
]

It must satisfy:

[
Z_C(s_t,a_t)
\overset D=
c_t^{real}
+
\gamma_C
Z_C
\left(
s_{t+1},
a_{t+1}^{\pi}
\right).
]

Target quantile sample:

[
Y_{C,j'}
========

c_t^{real}
+
\gamma_C(1-d_t)
Z_C^{-}
\left(
s_{t+1},
a_{t+1}^{\pi};
\tau_{j'}'
\right).
]

The exact definition of (a_{t+1}^{\pi}) must be documented. It should correspond to the behavior or target decision policy used by the implementation.

The quantile-regression loss is:

[
\mathcal L_C
============

\frac{1}{N_\tau N_{\tau'}}
\sum_{j=1}^{N_\tau}
\sum_{j'=1}^{N_{\tau'}}
\rho_{\tau_j}^{\kappa}
\left(
Y_{C,j'}
--------

Z_C(s_t,a_t;\tau_j)
\right).
]

The standard quantile Huber weighting must depend on:

[
\left|
\tau_j
------

I
\left(
Y_{C,j'}-
Z_C(s_t,a_t;\tau_j)<0
\right)
\right|.
]

The Bellman immediate term must be (c_t^{real}), not navigation reward and not predicted short-horizon cost.

---

# F22. Long-horizon upper-tail safety risk

Long-term risk is:

[
R_L(s_t,a)
==========

\operatorname{CVaR}_{\beta_L}^{+}
\left[
Z_C(s_t,a)
\right].
]

For IQN evaluation, tail fractions must be sampled using:

[
\tau_j
======

\beta_L
+
(1-\beta_L)u_j,
\qquad
u_j\sim U(0,1).
]

Therefore:

[
\tau_j\in[\beta_L,1].
]

The following sampling is incorrect for safety costs:

[
\tau_j=\beta_Lu_j.
]

That expression samples the lower-cost tail.

---

# F23. Short-term safe set

The short-term safe set is:

[
\mathcal A_H(s_t)
=================

\left{
a:
R_H(s_t,a)\leq\epsilon_H
\land
P_{\mathrm{col}}^H(s_t,a)\leq p_{\max}
\right}.
]

Both conditions are required.

---

# F24. Long-term safe set

The long-term safe set is:

[
\mathcal A_L(s_t)
=================

\left{
a:
R_L(s_t,a)\leq\epsilon_L
\right}.
]

---

# F25. Final dual-timescale safe set

The final safe set is exactly:

[
\mathcal A_{\mathrm{safe}}(s_t)
===============================

\mathcal A_H(s_t)
\cap
\mathcal A_L(s_t).
]

Equivalent Boolean implementation:

[
M_{\mathrm{safe}}
=================

M_H
\land
M_L.
]

The following are non-conformant:

[
w_HR_H+w_LR_L,
]

[
Q_R-\lambda_HR_H-\lambda_LR_L,
]

or any weighted replacement for the set intersection.

---

# F26. COLREGs rule-preferred set

For actions in the final safe set:

[
v_{\min}
========

\min_{a\in\mathcal A_{\mathrm{safe}}}
v_{\mathrm{COLREGs}}(s_t,a).
]

Define:

[
\mathcal A_{\mathrm{rule}}(s_t)
===============================

\left{
a\in\mathcal A_{\mathrm{safe}}:
v_{\mathrm{COLREGs}}(s_t,a)
\leq
v_{\min}+\delta_v
\right}.
]

COLREGs evaluation must occur after safety filtering.

An unsafe action cannot re-enter consideration because it has a favorable rule score.

---

# F27. Normal action selection

When:

[
\mathcal A_{\mathrm{safe}}\neq\varnothing,
]

the selected action is:

[
a_t^*
=====

\arg\max_{a\in\mathcal A_{\mathrm{rule}}}
Q_R(s_t,a).
]

Therefore the priority is:

[
\text{safety}

>

\text{COLREGs}

>

\text{task value}.
]

---

# F28. Empty-safe-set emergency decision

When:

[
\mathcal A_{\mathrm{safe}}=\varnothing,
]

define:

[
J_{\mathrm{emg}}(a)
===================

\max
\left{
\frac{R_H(s_t,a)}{\epsilon_H},
\frac{P_{\mathrm{col}}^H(s_t,a)}{p_{\max}},
\frac{R_L(s_t,a)}{\epsilon_L}
\right}.
]

Select:

[
a_t^*
=====

\arg\min_{a\in\mathcal A}
J_{\mathrm{emg}}(a).
]

The fallback must not be:

* random action;
* highest task Q-value;
* fixed starboard turn;
* fixed braking command.

A deterministic tie-breaker may be used and must be documented.

---

# F29. Target-compliance probability

For target (i) and candidate action (a):

[
\pi_{i,t}^{comp}(a)
===================

\frac{1}{L}
\sum_{\ell=1}^{L}
I_i^{comp}
\left(
X_i^{(\ell,a)},
X_o^{(a)},
r_{i,t}^{resp},
\sigma_{i,t}^{phase}
\right).
]

The compliance indicator must depend on:

* target future trajectory;
* candidate ownship future trajectory;
* encounter responsibility;
* encounter phase;
* action timing and direction.

It must not be determined only from a maneuver-mode label.

No single fixed analytical form for (I_i^{comp}) is mandated by this specification. The rule logic must instead be documented and tested using canonical COLREGs scenarios.

---

# F30. Required causal chain

The implementation must produce the following actual runtime dependency:

[
H_{i,t}
\rightarrow
\mathcal B_{i,t}
\rightarrow
p_i(X_i,Z_i\mid a)
\rightarrow
G_{t,H}(a)
\rightarrow
\mathcal A_H
\rightarrow
\mathcal A_{\mathrm{safe}}
\rightarrow
a_t^*.
]

In parallel:

[
(s_t,a_t,c_t^{real},s_{t+1})
\rightarrow
Z_C
\rightarrow
R_L
\rightarrow
\mathcal A_L
\rightarrow
\mathcal A_{\mathrm{safe}}.
]

A module that exists but whose output does not affect any downstream quantity is non-conformant.

---

# 3. Required formula-level verification

For every formula F01–F30, the implementation must provide:

1. Production file path.
2. Class name.
3. Function name.
4. Relevant line range.
5. Input names and tensor shapes.
6. Output names and tensor shapes.
7. Mathematical expression implemented by the code.
8. Explanation of equivalence to this specification.
9. Independent reference implementation.
10. Fixed-seed numerical comparison.
11. Absolute and relative error.
12. Runtime call-path evidence.
13. PASS, PARTIAL, FAIL or NOT TESTED status.

The independent reference implementation must not import or call the production implementation being tested.

---

# 4. Required tolerances

Unless a stronger project-specific tolerance is documented:

For float64 deterministic formula tests:

[
\mathrm{atol}\leq10^{-8},
\qquad
\mathrm{rtol}\leq10^{-6}.
]

For float32 neural and batched computations:

[
\mathrm{atol}\leq10^{-5},
\qquad
\mathrm{rtol}\leq10^{-4}.
]

Monte Carlo tests must use:

* identical fixed seeds;
* common random numbers where relevant;
* confidence intervals or repeated runs when exact equality is not expected.

---

# 5. Required end-to-end causal tests

## C01. Mode-switch propagation

Construct:

```text
CV for steps 1–20
CT_RIGHT from step 21 onward
```

Verify:

[
b(CV)\downarrow,
]

[
b(CT_R)\uparrow,
]

[
q_t
]

peaks near the true switch, and candidate-action risk rankings subsequently change.

## C02. Isolated observation outlier

Keep the target in CV but inject one large observation error.

Verify that UNKNOWN or entropy may temporarily increase, but the system returns toward CV rather than creating a persistent false switch.

## C03. Unseen maneuver

Use a behavior family excluded from training.

Verify that UNKNOWN probability or posterior entropy increases and that dangerous-action upper-tail risk increases.

## C04. Genuine action conditioning

For the same initial scene, evaluate multiple candidate actions.

Verify that, when action conditioning is enabled:

[
\Pi^{(a_1)}
\neq
\Pi^{(a_2)}
]

for at least one meaningful scenario.

Also verify that action-conditioned target distributions differ, not merely ownship trajectories.

When action conditioning is disabled, differences caused solely by the transition residual must disappear.

## C05. Dual-gate intersection

Inject:

| Action | Short safe | Long safe | Task Q |
| ------ | ---------- | --------- | -----: |
| A      | true       | false     |    100 |
| B      | false      | true      |     90 |
| C      | true       | true      |     10 |

The selected action must be C.

## C06. COLREGs ordering

Given multiple safe actions, verify that an action outside the rule-preferred set cannot win because of a higher task Q-value.

## C07. Emergency fallback

Force all actions to violate at least one safety constraint.

Verify that the selected action minimizes (J_{\mathrm{emg}}).

## C08. No repeated prediction-cost charging

For an identical realized transition, evaluate different prediction horizons (H).

Verify:

[
c_t^{real}(H_1)
===============

c_t^{real}(H_2).
]

Short-horizon predicted risk may change, but actual one-step safety cost must not.

## C09. Runtime dependency

Instrument or monkeypatch each major module:

* belief output;
* future transition;
* trajectory sampler;
* short-term risk;
* safety IQN risk;
* COLREGs score.

Verify that controlled changes to each output affect the expected downstream result.

A module that can be arbitrarily changed without affecting the final action is not active in the decision path.

---

# 6. Non-specified implementation details

The following details are not fixed by the method and must not be invented as theoretical contributions:

* exact EKF versus UKF choice;
* exact hidden-layer width;
* exact attention-head count;
* exact duration-distribution family;
* exact numerical values of ship-domain radii;
* exact COLREGs score weights;
* exact target-compliance indicator thresholds;
* exact curriculum schedule.

These must be configuration-driven and documented as implementation or experimental choices.
