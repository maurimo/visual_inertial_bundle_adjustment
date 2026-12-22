# Sensor model: rotation of the Earth

`--earth-rate-up <rad/s>` (Aria profile: 5.365e-5, the value for LaMAria's location; generic profile: 0, off).
Code: `InertialFactor` (`viba/problem/InertialFactor.cpp`), `SingleSessionProblem::setEarthRateWorld`.

## The model

A gyroscope measures the rotation of the body with respect to inertial space, while VI-BA's world frame is fixed to
the Earth, which turns at $\Omega = 7.292\cdot10^{-5}$ rad/s. Over a preintegration interval $\Delta t$ the measured
relative rotation is therefore

$$ R_{\text{prev,next}}^{\text{measured}} = R_{\text{prev},w}\;\exp(\omega_E\,\Delta t)\;R_{w,\text{next}} $$

with $\omega_E$ the Earth's angular velocity in world coordinates. VI-BA's world is gravity aligned but its heading
is arbitrary, so only the **vertical component** can be modelled without knowing north:
$\omega_E = (0, 0, \Omega \sin\varphi)$ at latitude $\varphi$. In Zurich (47.4 deg N, LaMAria):
$7.29\cdot10^{-5}\,\sin(47.37^\circ) = 5.37\cdot10^{-5}$ rad/s $= 0.184$ deg/min. The horizontal component
needs the direction of north and is not modelled. The value depends on the location of the recording: give
`--earth-rate-up` explicitly for other places.

## Estimated horizontal component

`--earth-rate-horizontal-std <rad/s>` (group Gravity; default 0, off). With a value > 0 the horizontal part
$h = (\omega_{E,x}, \omega_{E,y})$ of the Earth's angular velocity in world coordinates is one global optimization
variable (`SingleSessionProblem::earthRateHorizontal_init`), and the inertial factors of every IMU use
$\omega_E = (h_x, h_y, \omega_{\text{up}})$ with $\omega_{\text{up}}$ the given vertical value (`--earth-rate-up`, or the
z of `--earth-rate-world`). Prior: zero mean, the given std on each component (1e-4 is weak: the true value is
$7.292\cdot10^{-5}\cos\varphi$ towards north, 4.94e-5 at 47.4 deg N). Start: the x, y of `--earth-rate-world`,
else 0. With `--num-passes` the estimate of a pass is the starting value of the next (same prior).

Only the rotation rows of the inertial factor depend on $h$. With $R = C\,R_{\text{prev},w}\exp(\omega_E\Delta t)R_{w,\text{next}}$
($C$ the corrected pre-integrated rotation) and the rotation error $r = -\log R$:

$$ \frac{\partial r}{\partial \omega_E} = -\Delta t\; J_l^{-1}(\log R)\; C R_{\text{prev},w}\; J_l(\omega_E\,\Delta t), $$

of which the x, y columns are the Jacobian with respect to $h$ (`InertialFactor::evaluate`, `earthH_Jacobian`). The
variants: `InertialFactorEarthH` (plain), `InertialFactorScaleKnotsEarthH`, `InertialFactorGravityKnotsEarthH`.

Second IMU: its factor (`SecondaryImuInertialFactor`) evaluates the same inner factor at the IMU's states derived
from the body IMU's and the extrinsics, and shares the main IMU's Earth rate: the fixed vector, and, when the
horizontal part is estimated, the same variable (`SecondaryImuInertialFactorEarthH`, common or separate extrinsics).
The Earth rate enters only the inner factor, so its Jacobian is the inner one as it is (test:
`viba/problem/tests/TestSecondaryImuEarthRate.cpp`). Until 2026-12-04 the second IMU's factor kept the starting value
of the horizontal part when it was estimated.

Yaw-drift knots: they are switched off (log line `Yaw-drift knots: off (horizontal Earth rate ...)`) whenever the
horizontal rate is estimated or given non-zero by `--earth-rate-world`. The knot wrapper (`YawDrift.h`) evaluates a
factor with rig A as it is and rig B moved relative to A, which is exact only for factors invariant under a yaw of
the world. With a horizontal Earth rate the inertial factor in A's drift frame needs $R_z(-\Psi_A)\,\omega_E$, and
$\Psi_A$ (the accumulated knot yaw at A) depends on every knot before A, while a wrapped factor has two knots.
Leaving that out made the optimizer reject most steps (sequence_3_9).

Log: at the start one INFO line (prior std, initial value); after each optimizer call (scale-knot stage, main
optimization, loop bundle adjustment) a line `Earth rate estimate (pass k, <call>)` with the components, the
horizontal magnitude, the azimuth atan2(h_y, h_x) in degrees, the vertical value and the norm of the full vector
(Earth: 7.292e-5). Each pass's output folder gets `earth_rate.txt`: `hx hy up` [rad/s].

## Results

Score % (LaMAria control points), pass 1 / pass 2, older observations:

| recording | without | with |
|---|---|---|
| sequence_1_20 | 62.0 / 61.8 | 65.7 / 65.6 |
| sequence_1_19 | 71.5 / 84.3 | 75.1 / 88.7 |
| R_11_5cp | 97.3 / 96.7 | 97.9 / 97.3 |
| R_12_10cp | 59.7 / 64.1 | 57.6 / 61.4 |

The heading rate of the solution moves by about -0.02 deg/min, 9-15 % of the Earth's vertical rate (the gyro bias had
absorbed the rest), as in the filter. It helps where the remaining heading rate is positive and costs where it is
negative; one sample per recording, so the scores are an indication. The model is physically right and cheap (a
constant rotation per inertial factor), so it is on in the Aria profile.
