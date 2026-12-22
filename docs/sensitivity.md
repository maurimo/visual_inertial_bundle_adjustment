# Sensitivity to the hyper-parameters of the cost

`--sensitivity-out <dir>` asks, at the converged estimate of the last pass (after its open-loop optimization, before
the loop stage): how would the trajectory's slow heading drift, its scale and, with `--control-points`, its error
against the survey change if a weight, the Huber radius, an observation sigma, ... of the cost were changed? It
answers to first order by implicit differentiation, for all hyper-parameters at once, from one factorization. The
offline tool `tools/viba_sens.py <dir>` of the main repository turns the output into derivatives per
hyper-parameter.

## The math

The estimate $x^*(\theta)$ is a stationary point of the cost, $g(x^*, \theta) = \nabla_x C = 0$, with
$C = \tfrac12\sum_i c_i(\theta)\,\rho_i(s_i)$, $s_i = e_i^\top W_i e_i$. Differentiating the stationarity:

$$\frac{dx^*}{d\theta} = -H^{-1}\frac{\partial g}{\partial\theta}, \qquad
\frac{df}{d\theta} = \nabla f^\top\frac{dx^*}{d\theta} = -\lambda^\top\frac{\partial g}{\partial\theta},
\qquad \lambda = H^{-1}\nabla f .$$

With $g_i = \rho_i'(s_i)\,J_i^\top W_i e_i = \rho_i'\,u_i$ the gradient of factor $i$, every hyper-parameter that
scales factors gives $\partial g/\partial\theta = \sum_i c_i\, g_i$ with a known $c_i$, so one adjoint solve per
functional gives $g_i^\top\lambda$ for every factor, and every derivative is a weighted sum of those numbers:

- log-weight of a group: $c_i = 1$ on the group;
- Huber radius $a$ (cutoff $k$ fixed, $\theta = \log a$): $\rho' = a/r$ in the tail $a < r \le k$, so $c_i = 1$ on
  the tail, 0 elsewhere ($\rho'$ is continuous at $r = a$);
- observation sigma ($s \to s\,e^{-2\theta}$): $c_i = -2(1 + s\rho''/\rho')$, i.e. $-2$ inside, $-1$ in the Huber
  tail, $-2\rho'$ for Cauchy, plus the cutoff shell term below;
- cutoff $k$: $\rho'$ jumps from $a/k$ to 0 at $r = k$; the derivative is a shell density
  $df/dk \approx -\tfrac1w\sum_{|r-k|<w/2} (a/r)\,u_i^\top\lambda$ (needs the unit-weight $u_i^\top\lambda$, written
  for every factor, also those beyond the cutoff).

## Functionals

Linear in the key-rig poses ($\delta\psi_j$ the rotation of rig $j$ about world z, $\delta p_j$ its position
change, both in the world frame):

- `yawrate` [rad/s]: slope of the least-squares line of the heading against time,
  $\sum_j w_j\,\delta\psi_j$, $w_j = (t_j - \bar t)/\sum(t - \bar t)^2$; `yawrate_h1`, `yawrate_h2` the same over
  the first and second half of the recording (a line or a bend);
- `scale` [1]: $\sum_j (p_j - p_c)\cdot\delta p_j / \sum_j \lVert p_j - p_c\rVert^2$, horizontal, about the
  centroid.

With control points also $E_f$ = the sum over the control-point landmarks of $\lVert p - x_\text{survey}\rVert^2$
on the surveyed axes [m²]: all, odd and even tags by order of first detection (as `viba_cp_input.py --use
odd|even`), and horizontal-only variants. Sign: a positive derivative means raising $\theta$ raises $f$.

## Drift and scale knots

The drift (yaw) knots are a neutral over-parametrization put into the trajectory before every iteration: at the
linearization point they are 0, and the fixed point of the iteration (a zero step) is where the gradient in the
trajectory variables vanishes with the knots at 0, whatever their priors. The exact derivative of that fixed point
is therefore the one with the knots held constant: their rows and columns of $H$ are replaced by the identity and
their entries of every right-hand side are 0 (`Options::heldConstant`). Their priors, which act only within an
iteration, drop out. The scale knots (active only in the stage at the start of a pass, 1 at the end) are held the
same way. The functionals are then the physical trajectory's heading and positions.

## Gauge

Without control points and with the vertical-only Earth rate the cost is invariant under a world translation and a
rotation about the vertical: $H$ is singular along 4 directions. The functionals above are invariant
($\sum_j w_j = 0$, no position weight in `yawrate`; `scale` about the centroid), and so is every factor's $g_i$.
The factorization gets an anchor on the first key rig: $\kappa A^\top A$ on its pose block, $A$ selecting its
position and its rotation about world z (`--sensitivity-gauge posyaw`), $\kappa$ = `--sensitivity-anchor-scale`
times the mean of that block's diagonal. For a right-hand side orthogonal to the null space the anchored system's
solution solves $Hx = b$ exactly (it is the solution with $Ax = 0$), so the result does not depend on $\kappa$; the
iterative refinement runs against the true, un-anchored $H$, and its residual would show a right-hand side that is
not gauge-invariant. `--sensitivity-gauge-check 100` repeats the adjoint solves with $\kappa$ ×100 and /100.
With a horizontal Earth rate (`--earth-rate-gps`, `--earth-rate-world`) the yaw is observable and only the position
is anchored (`pos`); with control points nothing is (`none`): their priors fix the gauge, and with a large
`--control-points-sigma-infl` (1000 by default in this mode) they barely pull the trajectory.

## What is computed, how

`viba/problem/Sensitivity.{h,cpp}`: $H$ is the derivative of the gradient, the optimizer's Gauss-Newton matrix
$\sum_i \rho_i' J_i^\top W_i J_i$ plus the loss's second-order term $2\rho_i''\,u_i u_i^\top$ (`--sensitivity-hessian
exact`, the default; for the cost $\rho(s)$ the same reads $2\rho' J^\top J + 4\rho'' J^\top e e^\top J$ in whitened
units). In a Huber tail $\rho'' = -\rho'/(2s)$ and the factor's term becomes $\rho' J^\top(I - \hat e\hat e^\top)J$:
no curvature along its residual, which the Gauss-Newton matrix of the iterations over-states. Same sparsity, so the
solver set-up is the optimizer's; the iterations themselves are unchanged. For Huber the term keeps $H$ positive
semi-definite; for Cauchy beyond its scale it does not (such factors are counted in `summary.txt`, not patched, and a
failed factorization is reported). A tail factor gives rank 1 instead of 2, so a point seen mostly from the tail can
be (nearly) singular: at a converged state this was harmless on sequence_1_11, but 5 iterations into a run the
exact-kernel solve did not converge (relative residuals up to 25 in `summary.txt`) where the Gauss-Newton one did;
check the residuals, and use `gn` there. The Gauss-Newton version (`gn`) is computed as well and compared group by group
in `summary.txt` (`groups_gn.csv`). No Levenberg-Marquardt damping: the matrix is factorized with the optimizer's
direct solver (points eliminated); if the factorization fails, the smallest damping of a list that makes it finite is
used, and iterative refinement against the exact factor-by-factor $H v$ product removes it; `summary.txt` gives the
damping and the relative residuals (and, for a poorly converged solve, where its residual sits). Factors need `FactorStoreBase::linearizeWhitened` (whitened residual and Jacobian, $A = C^{-1}$,
$CC^\top = W^{-1}$); stores without it are counted in `summary.txt`.

Outputs in `<dir>`: `factors.csv` (one row per factor: group, $s$, $\rho'$, cost, $g_i^\top\lambda_f$ and
$u_i^\top\lambda_f$ per functional; visual rows with camera, track, observing and host rig, track length and span,
tag; 9-row inertial factors with the split over the rotation / velocity / position rows; column `point_id`: the
landmark's `point_id` in `session_observations.csv` on visual rows, -1 on the others; after it, as the last 12
columns, the raw inertial residuals described below), `groups.csv`
($df/d\log w$ per group), `dx_<group>.csv` (per key rig, $-H^{-1}g_k$ as world position and small-angle rotation;
visual groups also by camera and kernel zone), `dx_remaining.csv` (the remaining Gauss-Newton step $-H^{-1}g$),
`lambda_<f>.csv`, `stores.csv`, `meta.json`, `summary.txt` (cost, $\lVert g\rVert$, the remaining step and its
content in every functional, solver, damping, gauge, the check $\sum_k g_k = g$); with control points `tags.csv`,
`tags_response.csv`; with the gauge check `gauge_check.csv`.

### Raw inertial residuals in `factors.csv`

After `point_id`, the last 12 columns of `factors.csv` hold, on the inertial rows (groups `main_inertial` and
`secondary_inertial`), the factor's signed error **before whitening**: `e_rot_x,e_rot_y,e_rot_z` [rad],
`e_vel_x,e_vel_y,e_vel_z` [m/s], `e_pos_x,e_pos_y,e_pos_z` [m], then `e_rot_wx,e_rot_wy,e_rot_wz` [rad]. On every
other row the 12 fields are **empty**. They come from the factor's own evaluation at the state of the rest of the
dump (`FactorStoreBase::unweightedError`, `sensitivity::inertialResidual`), so the Earth rate, the time offsets and
the calibration correction, the scale and drift knots (at 1 / 0 here) and the extrinsics (direct or chained) are in
them exactly as in the cost; with the factor's precision matrix $W$, $e^\top W e$ is the row's `s`.

Notation (`InertialFactor::evaluate` in `viba/problem/InertialFactor.cpp`): for the IMU of the factor (the body
IMU, or the second IMU with its extrinsics at each rig), $R_{p w}$, $R_{n w}$ its rotation from world to IMU
coordinates at the first (prev, earlier) and the second (next, later) key rig of the factor;
$R_\text{meas} = R_{p n}$ the preintegrated rotation (gyro, with the first-order calibration correction);
$R_\text{pred} = R_{p w}\,\exp(\omega_E\,\Delta t)\,R_{w n}$ what the trajectory and the Earth rate $\omega_E$
predict for it.

- `e_rot` $= -\mathrm{Log}(R_\text{meas}^{-1} R_\text{pred}) = \mathrm{Log}(R_\text{pred}^{-1} R_\text{meas})$, so
  $R_\text{meas} = R_\text{pred}\exp(e_\text{rot})$: a rotation expressed in the frame of this IMU at the
  **second (later) key rig**.
- `e_rot_w` $= R_{w n}\, e_\text{rot}$ (world frame, the frame of the output trajectory, z up; $R_{wn}$ from the
  current state: $T_\text{bodyImu\_world}$ of the second rig, composed with the second IMU's extrinsics of that
  rig). Then $R_{wp} R_\text{meas} = \exp(e_\text{rot,w})\,(R_{wp} R_\text{pred})$: the attitude the gyro
  propagates to from the trajectory's start attitude is the trajectory's end attitude (with the Earth's rotation)
  turned further by $e_\text{rot,w}$ about world axes. **Sign:** `e_rot_wz` $> 0$ means that over the interval
  the gyro turned **more** counter-clockwise seen from above (about world +z) than the estimated trajectory (plus
  the Earth rate's turn) did, by `e_rot_wz` rad; negative: less (or more clockwise).
- `e_vel` $= \Delta V_\text{meas} - R_{pw}(v_n - v_p - g\,\Delta t)$: **measured minus predicted**, in the frame of
  this IMU at the **first (earlier) key rig** (for the second IMU, its own velocities: the body's plus
  $\omega \times$ lever arm).
- `e_pos` $= \Delta P_\text{meas} - R_{pw}(p_n - p_p - v_p\,\Delta t - \tfrac12 g\,\Delta t^2)$: **measured minus
  predicted**, same frame (first key rig).

Verified numerically in `TestSensitivity` (`InertialResidualFrameAndSign`, main IMU and a second IMU with
different extrinsics at the two rigs, Earth rate with a horizontal part): the preintegrated rotation turned by
$+\delta$ about world +z at the end gives `e_rot_w` $= (0, 0, +\delta)$ and `e_rot` $= \delta\,R_{nw}\hat z$; $+\Delta$
added to $\Delta V$ ($\Delta P$) gives `e_vel` (`e_pos`) $= +\Delta$; and $e^\top W e$ and $C^{-1} e$ reproduce the
store's $s$ and whitened error. The rows' `rig` / `rig2` are the factor's first and second key rig (inertial rows:
in time order). "World z up" is the problem's world z, the direction of the (constant) gravity $(0, 0, -g)$ that
the adapter sets up (with gravity knots the local gravity may tilt away from it).

### Influence vectors in `factors.csv`

Appended after `e_rot_wz` (all earlier columns unchanged): `rho2` ($\rho''(s)$, every row), then per functional
`u_<f>_rot_x..z, u_<f>_vel_x..z, u_<f>_pos_x..z` (inertial rows only), then per functional `u_<f>_0, u_<f>_1`
(visual rows only), then `e_0, e_1, px_u, px_v, sqrth_00, sqrth_01, sqrth_10, sqrth_11` (visual rows only); empty
elsewhere. With $r$ the factor's raw residual (the `e_*` 9-vector of an inertial row, `e_0, e_1` of a visual row),
$J$ its Jacobian, $W = A^\top A$ its precision matrix ($W = I$ for visual factors, which whiten inside):

$$u_f = \rho'\,W J\lambda_f = \rho'\,A^\top (AJ\lambda_f),\qquad \sum_c r_c\,u_{f,c} = g_i^\top\lambda_f = \texttt{gl\_}f,$$

so a change $\delta r$ of the residual (with $J$ fixed) moves $f$ by $-u_f\cdot\delta r$ to first order with the
Gauss-Newton matrix; with the exact-kernel one (`--sensitivity-hessian exact`, the default) the derivative of the
gradient adds $2\rho''(r^\top W J\lambda_f)\,W r$, i.e. $u_f + 2\,\rho_2\,\texttt{ul\_}f\,W r$ (for a visual row
$W r = r$). The inertial $u$ is in the components and signs of `e_rot` (frame of the IMU at the later key rig),
`e_vel`, `e_pos` (frame at the earlier key rig), measured minus predicted. The per-block split
$\sum_{c\in b} r_c u_{f,c}$ is *not* `gl_<f>_b<b>` (that splits the whitened rows; $A$ is lower triangular, not
block diagonal); only the total agrees. Visual rows: $r = S\,(\text{proj} - \text{obs})$ with $S$ = `sqrth_*` (the
observation's sqrtH from `session_observations.csv`, times $\sqrt{\text{row weight}}$ where `--visual-row-weight`
applies), proj the predicted pixel (rolling shutter and time shift included), obs = (`px_u`, `px_v`) in pixels: a
shift $\delta_\text{obs}$ of the observation moves $f$ by $(S^\top u_f)\cdot\delta_\text{obs}$. The observation is
looked up by (track, observing key rig, camera); `summary.txt` counts the rows where it is not found or not unique
and gives the check of the identity above per group.

`--sensitivity-only` (with `--sensitivity-out`): the last pass does not optimize (no iterations, no scale-knot
stages), so the analysis and the dump are at the state that pass starts from (with `--num-passes 1`: the input
trajectory and calibration, the points as triangulated and refined at the start). `--max-num-iterations 0` is not
the same: the optimizer always takes one step.

`--sensitivity-fd huber:<a>,visw:<c>,imuw:<c>` re-optimizes from the converged state with the changed
hyper-parameter and with nothing changed (base), and writes the measured change of every functional against the
prediction (with both matrices) to `fd.csv`; the state and the losses are restored afterwards. The
re-optimizations use the pass's settings, stop rule included (`--sensitivity-fd-full-iterations` runs all
`--sensitivity-fd-iters` iterations instead): a slow mode that the stop rule leaves unconverged shows up as a
measured / predicted ratio below 1 in both directions of the change.

### Finer groups: `--sensitivity-groups-ext`, and `--sensitivity-no-factors-csv`

`--sensitivity-groups-ext` (with `--sensitivity-out`) writes `groups_ext.csv`: the derivative of every functional
with respect to finer hyper-parameters, each a direct sum $-\sum_i c_i\,\texttt{gl}_{f,i}$ over the factors (no
further solve). With $p_r = \rho'(Ae)_r(AJ\lambda_f)_r$ (the split of $\texttt{gl}_f$ over the whitened rows) and
$q_r = \rho''(Ae)_r^2\,\texttt{ul}_f$, scaling the precision of row $r$ by $e^{c}$ moves $f$ by $-c\,(p_r + q_r)$.

- `visual`, by observation kind (`obs_kinds.csv` of `--pls-dir`; `kind_unknown` without it) and camera; the
  control-point landmarks' factors as key `tags` (any kind). `logw`: cost weight ($c = 1$, $-\texttt{gl}$);
  `logsigma`: the observation sigma (whitened residual $\times e^{-\theta}$ inside the loss, $c = -2(1 +
  s\rho''/\rho')$); `logscale`: the robust-loss scale (Cauchy $b$: $c = d\log\rho'/d\log b = 2(1 -
  \rho'_\text{unit})$; Huber radius and cutoff scaled together: $c = 1$ in the tail, 0 elsewhere, the cutoff's
  shell term left out). These are the derivatives with respect to the log of `--visual-kind-weight`,
  `--visual-kind-sigma`, `--visual-kind-loss-scale` at their current values, with the loss scale held (the
  adaptive Cauchy median is a pass-start decision, not differentiated). Per row also $n$, $\sum\rho/2$ and
  $\sum\rho'$.
- `inertial`, by IMU (`main` = body IMU, `secondary` = each further IMU) and block: `logw_rot|vel|pos` $=
  -\sum_{r\in b} p_r$ (they add up to the group's log weight; the precision scaling of the block is this plus
  $-\sum q_r$, zero for the trivial inertial loss). With `--inertial-diag-sigmas` (and `-extra`) the chain to
  that IMU's noise parameters, $\sigma = (g\sqrt{dt} + r_f,\ a\sqrt{dt},\ \tfrac12 a\sqrt{dt}\,dt + p_f)$,
  $dt$ the factor's key-rig span: `log_gyro_sigma` ($c = -2g\sqrt{dt}/\sigma_\text{rot}$ on the rotation rows),
  `log_accel_sigma` ($-2$ on the velocity rows, $-a\sqrt{dt}\,dt/\sigma_\text{pos}$ on the position rows),
  `log_rot_floor`, `log_pos_floor`, with the $q$ term. A clipped-sample factor (`--imu-clip-infl`) has the same
  $c$ (its inflation is a constant factor of $W$); the check reconstructs every factor's $W$ from the sigmas and
  lists the inflations it finds.
- `store`: every other store group of `groups.csv` by sensor (`cam<k>`, `imu<k>`, `-`) and whitened row, `logw_<row>`
  $= -\sum p_r$ (the row's weight as a cost weight). Rows named where the layout is known (IMU calibration
  tangent: `gyro_bias_x`, ..., `gyro_accel_time_offset`; camera intrinsics: `focal`, `cx`, `cy`, `k0..k5`, `p0,p1`,
  `s0..s3`, `readout_time`, `time_offset`; extrinsics: `tr_x..z`, `rot_x..z`, the SE3 log, translation part
  first), `r<k>` otherwise; rows of a store whose sqrt-information is not diagonal (full-matrix extrinsics
  priors and walks, a non-diagonal precision matrix) are marked `nondiag`. The sensor comes from the factor's
  calibration variables: the body IMU's omega priors have none (sensor `-`), a further IMU's have its
  extrinsics (`imu<k>`).

Columns: `family,key,sensor,theta,n,cost,d_<f>...,rho1_sum,note`. `groups_ext_check.txt` (also appended to
`summary.txt`) checks that the `logw` rows add up to `groups.csv` per group (visual, main / secondary inertial,
every store group; to rounding), the chain identity $(\log g + \log r_f) = d/d\log\sigma_\text{rot}$, the
reconstruction of the inertial $W$, and that the loss object found through the observation reproduces each visual
factor's $\rho'$.

If the adjoint solve failed (`summary.txt`: largest relative residual `inf`, e.g. the exact-kernel Hessian a few
iterations into a run; use `--sensitivity-hessian gn` there) every derivative is NaN and the check's `max rel`
shows 0: read its `sum/group` values. The kind options are the parameters of the visual rows: see
`--visual-kind-weight`, `--visual-kind-sigma`, `--visual-kind-loss-scale` (`kind:v` or `kind@cam:v`,
comma-separated; control-point landmarks never affected; `obs_kinds.csv` required).

`--sensitivity-no-factors-csv` skips writing `factors.csv` (gigabytes on full recordings); everything else is
computed and written as before.

## Exact, and approximated

Exact (to the solve's residual): the first-order response of the stationary point of *this* cost to the
hyper-parameters, if $H$ is the true Hessian. Approximated or left out:

- $H$ leaves out the residuals' own second derivatives $\sum_i \rho_i'\,(\nabla^2 e_i)^\top W e_i$, which scale with
  the residual size (the unit test measures their effect with a finite-difference Hessian; the real-data finite
  differences report measured / predicted with the exact-kernel and with the Gauss-Newton matrix);
- the estimate must be converged: the remaining step's content in each functional is in `summary.txt`; the heading
  rate is a soft mode, where this matters most;
- no derivative through what is decided at a pass start (re-triangulation, track selection and gates), through
  later passes, or through the loop stage;
- the cutoff is non-smooth: its derivative is a shell estimate with sampling noise;
- linear: large changes (e.g. switching Huber to Cauchy) are indicative only.
