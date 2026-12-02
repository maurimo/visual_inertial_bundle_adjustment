# Inertial factor: the frame of the calibration correction

Code: `InertialFactor` (`viba/problem/InertialFactor.cpp`; `evaluateInertialFactor` and `inertialInformation` in
`viba/problem/InertialFactor.h`), the preintegration in `lib/motion/preintegration` (`computePreIntegration`,
`combineJacs`, `integrate`, `dRvp_dStartTime`, `dRvp_dEndTime`). Tests: `viba/problem/tests/TestInertialFactor.cpp`.
Diagnostic: `--check-preint-lin <prefix>`.

## Summary

The preintegration of an interval between two key rigs stores, besides the integrated rotation, velocity and
position, their Jacobian $J$ with respect to the IMU calibration, so that while the calibration moves by $d$ during
an optimization pass the factor corrects the frozen preintegration to first order instead of integrating again. The
rotation rows of $J$ are for a perturbation on the **left** of the preintegrated rotation, $R' = \exp(J_R d)\,R$.
The factor applied them on the **right**, $R' = R\,\exp(J_R d)$: a correction of the right size in the wrong frame,
wrong by $(R - I)\,J_R d$ (or $(I - R^\top) J_R d$ in the frame of the next rig). The size of that error is
$2\sin(\theta/2)$ times the correction for a rotation $\theta$ between the key rigs (perpendicular part), so it was
small with key rigs 0.1 s apart and of the order of the correction itself with key rigs 1.6 s apart, when the head
turns by tens of degrees. It affects the calibration parameters whose rotation rows are not zero: gyro bias, gyro
scale, gyro non-orthogonality and the reference time offset.

The fix (2026-12-02): the correction is turned into the frame of the next rig, $c = R^\top J_R d$, and applied as
$\hat R^{-1} = \exp(-c)\,R^{-1}$; the calibration Jacobian of the rotation error is
$J_l^{-1}(-e_R)\,J_l(-c)\,R^\top J_R$, exact at any size of $c$. The preintegration covariance `rvpCov` has its
rotation noise on the left as well, while the factor's rotation error is in the frame of the next rig: the
information matrix is now built from `rvpCov` with its rotation rows and columns turned by $R^\top$ (the
rotation-velocity and rotation-position correlations were misplaced, by up to 0.28 in units of correlation for a
63° interval).

Code bases derived from this one (including ports to other languages) have the same factor unless they changed it;
the [test recipe](#testing-an-implementation) below decides it in a few lines.

## The convention of the preintegration: left perturbations

`RotVelPos` (`MotionIntegral.h`) holds $R = R_{\text{prev,next}}$ (next IMU frame to previous IMU frame), the
integrated specific force $\Delta V$ and its double integral $\Delta P$, both in the previous IMU frame. Its tangent
space is defined by `boxPlus` / `boxMinus` in `MotionIntegral.cpp`:

$$ \text{boxPlus}(x, \delta) = \big(\exp(\delta_R)\,R,\; \Delta V + \delta_V,\; \Delta P + \delta_P\big), $$

a rotation perturbation on the left. Every Jacobian of the preintegration follows it:

- `integrate` (one step with constant compensated gyro $\omega$ and accelerometer $a$ over $\Delta t$): the
  rotation block of the Jacobian with respect to $\omega$ is $J_l(\omega\Delta t)\,\Delta t$, the left Jacobian of
  SO(3), i.e. $\exp((\omega + \delta\omega)\Delta t) \approx \exp(J_l\,\delta\omega\,\Delta t)\exp(\omega\Delta t)$.
- `combineJacs` (concatenation $c = a \circ b$, $R_c = R_a R_b$): $\delta_{R,c} = \delta_{R,a} + R_a\,\delta_{R,b}$,
  which is the rule for left perturbations: $\exp(\delta_a) R_a \exp(\delta_b) R_b = \exp(\delta_a + R_a\delta_b)
  R_a R_b$ to first order.
- `dRvp_dStartTime` / `dRvp_dEndTime` (the reference time offset): moving the start of the interval by $\tau$ removes
  $\exp(\omega_0\tau)$ on the left ($-\omega_0$), moving the end adds $\exp(\omega_1\tau)$ on the right, written on
  the left as $R\,\omega_1$.

So the calibration Jacobian `PreIntegration::J` (9 rows, one column per calibration tangent component, the tangent
of `ImuCalibParam::boxPlus`) means

$$ R(c_0 \boxplus d) \approx \exp(J_R d)\,R(c_0),\qquad
   \Delta V(c_0 \boxplus d) \approx \Delta V + J_V d,\qquad
   \Delta P(c_0 \boxplus d) \approx \Delta P + J_P d. $$

The covariance `PreIntegration::rvpCov` is propagated with the same Jacobians (`rvpRvp1Jac` from `combineJacs`, the
sample-noise columns from `integrate`), so it is the covariance of $(\varepsilon, \delta V, \delta P)$ with the
rotation noise on the left as well: $R_{\text{measured}} = \exp(\varepsilon)\,R_{\text{true}}$.

## What the factor did

The rotation error of the factor is

$$ e_R = -\log\big(\hat R^{-1}\,R_{\text{prev},w}\,E\,R_{w,\text{next}}\big), $$

with $\hat R$ the corrected preintegrated rotation and $E$ the rotation of the Earth over the interval
([earth_rotation.md](earth_rotation.md)); velocity and position errors add $J_V d$ and $J_P d$ to $\Delta V$ and
$\Delta P$ (no frame question there). Until 2026-12-02 the code (as inherited from upstream) was

```cpp
const SO3 R_rotCorrection = SO3::exp(-preintCorrection.head<3>());          // exp(-J_R d)
const SO3 corrected_R_ImuNext_ImuPrev = R_rotCorrection * R.inverse();      // exp(-J_R d) R^-1
...
dLogRotErr_dResidualCorrection = dLogRotErr_dLeftRotError * SO3::leftJacobian(-preintCorrection.head<3>());
```

i.e. $\hat R = R\,\exp(J_R d)$, a right perturbation. Since $R\exp(u) = \exp(Ru)\,R$, this applied the correction
$R\,J_R d$ instead of $J_R d$: the right size, turned by the interval's own rotation. Its Jacobian was the exact
derivative of that (wrong) residual, so the optimizer saw a consistent but wrong model: the calibration had a
wrong lever on the rotation errors while it moved inside a pass.

## Size of the error

The error of the correction is $|(R - I)\,u| = 2\sin(\theta/2)\,|u_\perp|$ for a correction $u = J_R d$ and a
rotation $\theta$ between the two key rigs ($u_\perp$: the part of $u$ perpendicular to the rotation axis; the part
along the axis is not affected):

| rotation between key rigs $\theta$ | 3° | 6° | 10° | 20° | 45° | 60° | 90° |
|---|---|---|---|---|---|---|---|
| error / correction, $2\sin(\theta/2)$ | 0.05 | 0.10 | 0.17 | 0.35 | 0.77 | 1.00 | 1.41 |

Head-worn devices turn at tens of degrees per second: with key rigs 0.1 s apart $\theta$ is a few degrees and the
error a few percent of a correction that is itself small within a pass; with key rigs 1.6 s apart $\theta$ is often
45-90° and the correction is as wrong as it is large. In the synthetic test (`ReintegrationLongInterval`, 1.6 s,
63° of rotation) the mismatch between the corrected and the re-integrated rotation error, relative to the change
the calibration step makes, is 0.72-1.04 with the old code (gyro bias, gyro scale, gyro non-orthogonality, reference
time offset) and 2.6e-5 to 1.0e-3 with the fix (second order: it halves when the step is halved).

## Symptoms on real data

Aria glasses, key rigs 1.6 s apart, 36 min recordings (LaMAria), multi-pass VI-BA, before the fix:

- A converged pass was not a fixed point: the next pass, which integrates the IMU again at the calibration the pass
  ended with, moved the trajectory by metres.
- The gyro bias, the time offsets and the gravity magnitude crept by a fixed ratio (about 0.7) per pass.
- `--check-preint-lin`: the inertial cost with the frozen preintegrations and their correction was 810, the same
  factors after re-integration at the same calibration 5357. One component at a time, the mismatch between
  correction and re-integration on the rotation rows was 0.6-1.3 times the change itself for gyro bias, gyro scale,
  gyro non-orthogonality and the reference time offset (the accelerometer parameters have no rotation rows).
- Benchmark scores rose by 3-10 points per pass and never settled.

With the fix the same mismatch (relative to the change) is 1e-6 to 9e-5 for those parameters, 7e-4 to 3e-3 for the
time offsets, the two costs are 230.6 and 232.3, and the passes settle.

## The fix

### Residual

Write the left correction on the right with the adjoint: $\exp(J_R d)\,R = R\,\exp(R^\top J_R d)$. With
$c = R^\top J_R d$ (the correction in the frame of the next rig):

$$ \hat R^{-1} = \exp(-c)\,R^{-1},\qquad e_R = -\log\big(\exp(-c)\,R^{-1} A\big),\quad
   A = R_{\text{prev},w}\,E\,R_{w,\text{next}}. $$

(Equivalently $\hat R^{-1} = R^{-1}\exp(-J_R d)$; the two are the same rotation.)

### Jacobian with respect to the calibration

$\exp(-(c + \delta c)) = \exp(-J_l(-c)\,\delta c)\,\exp(-c)$, so the argument of the logarithm is perturbed on the
left by $-J_l(-c)\,\delta c$ and

$$ \frac{\partial e_R}{\partial d} = J_l^{-1}(-e_R)\;J_l(-c)\;R^\top J_R , $$

with $J_l$ the left Jacobian of SO(3) (Sophus `SO3::leftJacobian`); $-J_l^{-1}(-e_R)$ is the derivative of $-\log$
for a left perturbation (`dLogRotErr_dLeftRotError` holds $J_l^{-1}(-e_R)$; its sign and that of the perturbation
cancel), and $J_l(-c)R^\top = R^\top J_l(-J_R d)$. The velocity
and position rows are $J_V$ and $J_P$ as before; the Jacobians with respect to poses, velocities and gravity are
unchanged (they are written with the corrected rotation).

This is exact for any size of $c$, which matters because the optimizer evaluates the Jacobian wherever the
calibration is, not at the preintegration's evaluation point. A form that is right only to first order, e.g.
$J_l^{-1}(-e_R)\,\mathrm{Adj}(R^{-1}\exp(-J_R d))\,J_l^{-1}(-J_R d)\,J_R$ (a first version of this fix), differs
from it by about $|J_R d|^2/12$ relative: $8\cdot10^{-4}$ at $|J_R d| = 0.1$ rad, $7.5\cdot10^{-3}$ at 0.3 rad
(central differences of the bare rotation error against both forms; the exact one agrees to $10^{-10}$). In
`JacobiansFarFromEvaluationPoint` (the whole factor, 1.6 s interval) the first-order form is off by $8.2\cdot10^{-5}$,
$7.3\cdot10^{-4}$ and $2.0\cdot10^{-3}$ at $|J_R d|$ = 0.05, 0.15 and 0.25 rad, the exact one by at most
$3\cdot10^{-10}$ (tolerance $10^{-6}$). The residual of that first version was already right, so it passes
`ReintegrationLongInterval`; the old upstream code had a consistent (exact) Jacobian of its wrong residual and passes
the Jacobian tests but not `ReintegrationLongInterval`.

### Code

```cpp
// viba/problem/InertialFactor.cpp, InertialFactor::operator()
const Vec9 preintCorrection = preintegrationData_.J * deltaCalib;     // deltaCalib = calib boxMinus calibEvalPoint
const Vec3 rotCorrection = preintegrationData_.rvp.R.inverse() * preintCorrection.head<3>();   // c = R^T J_R d
const SO3 R_rotCorrection = SO3::exp(-rotCorrection);
const SO3 corrected_R_ImuNext_ImuPrev = R_rotCorrection * preintegrationData_.rvp.R.inverse(); // exp(-c) R^-1
const SO3 R_rotErr = corrected_R_ImuNext_ImuPrev * prev_T_imu_world.so3() * R_earth_ *
    next_T_imu_world.so3().inverse();
const Vec3 logRotErr = -R_rotErr.log();
...
const Mat33 dLogRotErr_dLeftRotError = SO3::leftJacobianInverse(-logRotErr);
const Mat33 dLogRotErr_dResidualCorrection = dLogRotErr_dLeftRotError *
    SO3::leftJacobian(-rotCorrection) * preintegrationData_.rvp.R.inverse().matrix();
calib_Jacobian << dLogRotErr_dResidualCorrection * J.topRows<3>(), J.bottomRows<6>();
```

Every variant of the factor goes through this code: `InertialFactorGravityKnots`, `InertialFactorScaleKnots` and
`SecondaryImuInertialFactor` hold an `InertialFactor` and call it, and the drift-knot wrapper `YawDrifted` wraps
those.

### Covariance

The factor is weighted with the inverse of `rvpCov` (`inertialInformation`, used by
`SingleSessionProblem::addInertialFactor` for every variant). `rvpCov` is the covariance of
$(\varepsilon, \delta V, \delta P)$ with $R_{\text{measured}} = \exp(\varepsilon)\,R$, while at the true states
the factor's rotation error is

$$ e_R = -\log\big(R_{\text{measured}}^{-1}\,R\big) = -\log\big(R^{-1}\exp(-\varepsilon)R\big)
       = R^\top \varepsilon , $$

the same noise in the frame of the next rig; $e_V = \delta V$, $e_P = \delta P$. So the covariance of the error is
$T\,\text{rvpCov}\,T^\top$ with $T = \mathrm{diag}(R^\top, I, I)$: the rotation rows and the rotation columns
turned by $R^\top$. The rotation block itself is nearly isotropic (equal gyro noise on the three axes) and changes
little; the cross terms rotation-velocity and rotation-position change with the rotation of the interval. They are
large: a rotation error $\varepsilon$ turns the integrated specific force $\Delta V$ (about gravity times the
interval, 15 m/s over 1.6 s) by a velocity of size $|\varepsilon|\,|\Delta V|$.

Checked numerically (`ResidualCovariance`): the 1.6 s interval of the test (63° of rotation), 2500 draws of
independent Gaussian noise on every gyro and accelerometer sample (the noise model's per-sample variances),
preintegrated at the true calibration, the factor's error evaluated at the true states; empirical covariance $C$
against the model covariance $M$:

| model $M$ | max $\lvert L^{-1} C L^{-\top} - I\rvert$ | $\mathrm{tr}(M^{-1}C)$ (9) | rot-rot | rot-vel | rot-pos | vel-vel | vel-pos | pos-pos |
|---|---|---|---|---|---|---|---|---|
| `rvpCov` as it is | 0.311 | 9.36 | 0.046 | **0.283** | **0.202** | 0.038 | 0.027 | 0.022 |
| `rvpCov` turned by $R^\top$ | 0.051 | 9.06 | 0.048 | 0.028 | 0.020 | 0.038 | 0.027 | 0.022 |

($M = LL^\top$; the block columns give the largest $|C_{ij} - M_{ij}| / \sqrt{C_{ii}C_{jj}}$ in each block, i.e. the
error in units of correlation; the sampling error of one entry is about $1/\sqrt{2500} = 0.02$.) With the turn every
block is at the sampling level; without it the velocity and position blocks are right but the correlations of the
rotation with velocity and position are off by 0.2-0.3. The total weight changes less ($\mathrm{tr}(M^{-1}C)$ 9.36
instead of 9): the old weighting was not far off in size but misplaced the correlations.

```cpp
// viba/problem/InertialFactor.cpp, inertialInformation
const Mat33 Rt = preintegrationData.rvp.R.inverse().matrix();
Mat99 cov = preintegrationData.rvpCov;
cov.topRows<3>() = (Rt * cov.topRows<3>()).eval();
cov.leftCols<3>() = (cov.leftCols<3>() * Rt.transpose()).eval();
return cov.llt().solve(Mat99::Identity());
```

For another code base the check is the same: draw noise for every IMU sample, preintegrate, evaluate the factor at
the true states (those of the noise-free preintegration), and compare the empirical covariance of the error with the
inverse of the factor's weight, block by block.

## Testing an implementation

The test does not need to read the code: it compares the factor's own correction with what the correction is
meant to approximate, a new preintegration at the changed calibration.

1. **Signal.** Synthesize IMU samples at 1 kHz (sample and hold, as the preintegration assumes) over about 2.4 s:
   a smooth angular rate of about 0.8 rad/s, e.g.
   $\omega(t) = (0.5 + 0.3\sin 3t,\; -0.6\cos 2t,\; 0.5\sin(1.1t + 0.3))$ rad/s, and a specific force of about
   10 m/s² with a few m/s² of variation, e.g. $f(t) = (1.5\sin 2.5t,\; 9 + \cos 1.7t,\; 2\sin(1.3t + 1))$ m/s².
2. **Interval.** One factor interval of 1.6 s inside it, so that the preintegrated rotation is large (here about
   63°; anything above 45° shows the error clearly). If the calibration has time offsets, put the ends of the
   interval between samples (here 0.5 ms and 0.14 ms after a sample for the gyro and accelerometer windows), so that
   moving an offset by the test step does not cross a sample: the preintegration is then linear in the offset.
3. **Preintegrate** at a calibration $c_0$ (a factory calibration with non-trivial scale, non-orthogonality and
   offsets): $R_0, \Delta V_0, \Delta P_0, J$.
4. **States.** Any previous and next pose, velocity and gravity (consistent with the preintegration or not; a
   non-zero error is fine).
5. **For each calibration tangent component** $k$, a step $d = s_k e_k$ with $s_k$ small but well above rounding
   (here: gyro bias 2e-3 rad/s, accelerometer bias 2e-2 m/s², scales and non-orthogonality 1e-3, time offsets
   2e-4 s), $c_1 = c_0 \boxplus d$, and at the same states:
   - $r_{\text{base}}$ = factor error with the preintegration at $c_0$ and the calibration $c_0$ (no correction);
   - $r_{\text{corr}}$ = factor error with the preintegration at $c_0$ and the calibration $c_1$ (the factor's
     first-order correction);
   - $r_{\text{reint}}$ = factor error with a new preintegration at $c_1$ and the calibration $c_1$ (no correction).
6. **Per block** (rotation, velocity, position) the ratio $|r_{\text{corr}} - r_{\text{reint}}| /
   |r_{\text{reint}} - r_{\text{base}}|$ (skip blocks where the change is zero, e.g. accelerometer parameters on the
   rotation). A correct factor gives ratios of the order of the relative step (here at most 1.0e-3 on the rotation
   rows and 7.7e-3 overall, the largest where the first-order change of a block happens to be small; the test's
   threshold is 2e-2); the right-side correction gives rotation ratios of the order of $2\sin(\theta/2)$ (0.72-1.04
   here) for every gyro parameter and the reference time offset.

A quicker check at the level of the preintegration alone: compare $R(c_1)$ with $\exp(J_R d)\,R(c_0)$ and with
$R(c_0)\exp(J_R d)$; the first agrees to second order, the second does not. This tells which convention $J$ has; the
factor test above tells whether the factor uses it.

Two more checks belong with it: the calibration Jacobian against central differences of the factor error **away**
from the evaluation point (e.g. $|J_R d|$ = 0.05, 0.15, 0.25 rad, where only the exact derivative agrees to 1e-6),
and the covariance check of the previous section.

In this code base: `TestInertialFactor` (`ReintegrationLongInterval`, `JacobiansFarFromEvaluationPoint`,
`ResidualCovariance`), and on real data `--check-preint-lin <prefix>` (after each pass: the inertial cost with the
correction against after re-integration, and the same one calibration component at a time, with the preintegration
rotation corrected on the left and on the right; the run's results are not changed).

## Re-integration at each pass stays

Each pass of a multi-pass run integrates the IMU again, at the calibration the previous pass ended with
(`SingleSessionAdapter::regenerateAllPreintegrationsFromImuMeasurements` when the problem is set up). That is
wanted and unchanged: it removes the second-order error of the correction and resets the evaluation point, while
the correction keeps the factor consistent with the calibration as it moves inside a pass, without integrating
again at every iteration (`--recompute-preint` does that, at a cost). Both are needed; the fix only makes the
correction inside a pass right, so that a converged pass is (to second order) a fixed point of the next one.
