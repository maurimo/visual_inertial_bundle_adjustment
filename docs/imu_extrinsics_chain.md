# Second IMU's extrinsics through its camera

`--imu-extr-parent-cam` (Aria profile: `imu-left:camera-slam-left`; generic: `none`).

## Why

The Aria glasses have two IMUs, each 7 mm from a SLAM camera: imu-right (the body IMU, index 0) next to
camera-slam-right, imu-left next to camera-slam-left, 129-134 mm away across a frame that flexes. In the direct form
every sensor's extrinsics are their own variables relative to the body IMU: `T_Cam_BodyImu` for each camera and
`T_Imu_BodyImu` for the second IMU, each per calibration window (~5 s) with a random walk between windows and a
factory prior. When the frame bends, camera-slam-left and imu-left move together relative to the body IMU, but the
direct form lets their two extrinsics walk independently, each with its own (small) walk.

## The model

A tree rooted at the body IMU:

    body IMU (imu-right)
      +-- camera-slam-right      T_Cam_BodyImu (as before)
      +-- camera-slam-left       T_Cam_BodyImu (as before)
            +-- imu-left         T_Imu_Cam: the rigid link, a new variable per calibration window of the IMU

The pose of imu-left in the body IMU is derived, with the camera's variable of the same rig:

    T_Imu_BodyImu = T_Imu_Cam * T_Cam_BodyImu

and `T_Imu_BodyImu` of that IMU is no longer a variable. The link has the IMU extrinsics' prior and walk: the factory
prior centred on `T_Imu_BodyImu(factory) * T_Cam_BodyImu(factory)^-1` with the IMU-extrinsics turn-on std (inflated by
`--imu-extr-fprio-infl`), and the IMU-extrinsics random walk between windows (`imuBodyImu...RandomWalkVar`,
`--imu-extr-rw-infl`). It starts at `T_Imu_BodyImu(input) * T_Cam_BodyImu(input)^-1` of the same calibration state, so
the derived pose starts where the direct form's variable does. Removing the second IMU leaves the cameras' model
exactly as it is with one IMU (the cameras' variables, priors and walks do not change).

## Factors

Every variant of the second IMU's inertial factor (plain, with the Earth-rate variable, with the scale knots, with
both, with the drift knots; one or two extrinsics windows across the factor) takes the composed pose through one
wrapper, `ChainedImuExtrinsics` (`viba/problem/InertialFactor.cpp`). With left perturbations,
$\exp(\delta)\,T_{IC}T_{CB} = \exp(\delta)\,T_{IB}$ and $T_{IC}\exp(\delta)\,T_{CB} = \exp(\mathrm{Ad}(T_{IC})\delta)\,T_{IB}$,
so

$$\frac{\partial e}{\partial T_{IC}} = \frac{\partial e}{\partial T_{IB}}, \qquad
\frac{\partial e}{\partial T_{CB}} = \frac{\partial e}{\partial T_{IB}}\,\mathrm{Ad}(T_{IC}).$$

The wrapper keeps the inner factor's variables in place (the drift-knot wrapper addresses rig B's pose and velocity by
position) and replaces its extrinsics by the chain's variables. A variable may appear only once in a factor, so there
are four forms, by which variables the two rigs share: one link and one camera variable (Common; the inner factor's
common form), two of each (Separate), one link and two cameras (SharedLink: a variable's Jacobian is the sum over the
rigs), two links and one camera (SharedCam). The IMU and camera extrinsics windows are the same rig ranges, so
factors are Common or Separate; the shared forms come with one of the two at factory (`--calib-factory imu-extr` or
`cam-extr`: a single constant variable).

The omega prior of the second IMU uses the composed rotation the same way. The scale-knot convention is unchanged:
the composed extrinsics are metric and the lever arm is scaled inside the factor (`docs/scale_knots.md`).

## Outputs

`online_calibration.jsonl` gives imu-left's pose from the derived `T_Imu_BodyImu`, as do the calibration statistics
(`--eval-calib-vs-factory`). The histograms of the IMU-extrinsics walk and prior are those of the link.

## Options

- `--imu-extr-parent-cam imu:camera[,imu:camera...]`: an index or a label each (`1:0`,
  `imu-left:camera-slam-left`); `none` for the direct form. Aria profile default `imu-left:camera-slam-left`,
  resolved by label (skipped when the recording has no imu-left besides the body IMU); generic default `none`. An
  entry given on the command line that names a missing sensor or the body IMU is an error. One log line says which
  form is used.

Tests: `viba/problem/tests/TestImuExtrChain.cpp` (finite-difference Jacobians of every variant and form; equality with
the direct factor on the composed extrinsics).
