# Control points: surveyed landmarks as absolute constraints

`--control-points <csv>` pins the trajectory to surveyed points. The LaMAria recordings pass about 26
control points per recording, surveyed to 1 cm horizontally and 3 cm vertically (about half of them
without a height). A run with them is a pseudo ground truth, and its calibration estimates show which
calibration model the data support.

## What it is

Each visit of a control point is an ordinary landmark of `session_observations.csv`, observed at key
rigs. The option adds a prior on that landmark's world position $p$ at its surveyed position $x$.
Each axis $k$ that has a surveyed value and a finite $\sigma_k > 0$ gets the residual

$$ r_k = (p_k - x_k) / \sigma_k $$

The prior is quadratic, with no robust loss. An axis without a value (`nan` height, or a `nan`,
zero, negative or infinite sigma) gives a residual of 0 with a zero Jacobian row: that axis is free.
The factor is `SingleSessionProblem::addControlPointPrior` (`viba/problem/PriorFactor.cpp`, math in
`viba/problem/ControlPointPrior.h`). All the priors are in one factor store.

The landmark's observations are ordinary visual factors, with the usual robust loss. The survey
reaches the trajectory only through them: trajectory and landmark move together in the
linearised problem.

## Input contract

These files are made by the converter, not by VI-BA:

- **World frame.** The input folder's world frame is already the local survey frame (x east, y
  north, z up, metres). The start trajectory has been moved into it by a rotation about the
  vertical and a translation, so it is off only by the start's drift (metres).
- **`session_observations.csv`** holds the control points as observation rows with their own
  point ids:
  - one landmark per visit of a control point;
  - observed only at key rigs, 2 to about 25 observations over up to about 35 s, from both cameras;
  - `sqrt_h` = 1 (1 px).
- **The control-point file** (`--control-points`):
  - header `point_id,name,x,y,z,sigma_x,sigma_y,sigma_z`, one row per landmark;
  - `z` and `sigma_z` are `nan` for points without a surveyed height;
  - `name` must not contain a comma.

## How the listed landmarks are handled

`viba/single_session/ControlPoints.cpp`, `InitPointTracks.cpp`, `VisualFactors.cpp`.

- **Every observation is kept.**
  - All the observations of a listed id that fall on key rigs of the optimized range go into the
    problem.
  - There is no triangulation inlier test (RANSAC, refinement thresholds), no minimum number of
    observations (`--triang-min-inliers`), no sky test (`--sky-*`) and no row drop
    (`--visual-row-weight 0`).
  - Each pass triangulates all tracks again; the listed ones get the same treatment in every pass.
  - Each landmark takes the same place in the order of the variables that it would take as an
    ordinary track.
- **Start position.** A landmark starts at the position triangulated from its observations on the
  start trajectory, not at the surveyed position.
  - Triangulation is RANSAC plus refinement, as for ordinary tracks, but 2 inlier rays are enough.
  - If triangulation fails, the log says so and the landmark starts at the surveyed position. A
    missing coordinate (the height) then comes from the camera of its middle observation. Point
    refinement leaves such a landmark alone, because its observations alone may not hold it.
- **World coordinates.** The landmark stays in world coordinates whatever `--point-param` says
  (default `hostmix`: other points live in a host rig). Its prior is then a constant diagonal
  linear residual of the variable.
  - A prior on a hosted point would depend on the host rig's pose and on inverse depth. It would
    be non-linear and would add a pose block per prior. It would not help: a control point is seen
    from a few metres away within about 35 s, so the far-point issue that hosted points solve does
    not apply.
- **Loop-closure pose graph.** When the pose graph's correction is put into the trajectory, the
  landmark is carried along with the rig of its middle observation, as a hosted point would be.
  This keeps its observations consistent with the corrected trajectory. The loop bundle
  adjustment then restores the balance with the prior.
- **Through the loop stage.** The priors stay in the problem through the loop stage (they are an
  ordinary store; only the loop observations are matrix-free).
- **A listed id with no observation stops the run.** This applies to an id with no observation at
  all, none at a key rig, or none in the optimized rig range. The message names the id and says
  which case applies.

## Options

| option | default | meaning |
|---|---|---|
| `--control-points <csv>` | none | the file above |
| `--control-points-sigma-infl <f>` | 1 | multiplies every sigma of the file |

## What is switched off, and why

With `--control-points`, the program prints one line (`Control points: switched off ...`) and turns
off the following:

- **Scale knots** (`--scale-knot-sec`) and **drift knots** (`--yaw-knot-sec`). They re-parametrize
  slow motions of the whole trajectory (scale, heading, position drift) that the survey now pins.
  - The scale-knot stage rescales the trajectory and the points about each rig. It would move the
    control landmarks off their survey for nothing.
  - The drift knots need hosted points and an exact gauge that absolute priors break.
- **The heading prior of `--earth-rate-gps`** (`--earth-rate-gps-yaw-prior-std`). It holds the
  heading of the first key rig at its pass-start value, against the survey.

**Gauge check.** VI-BA has no other gauge fixing that would fight the priors:

- `constrainPositionAndYaw` is used only by `computeCovariances`.
- `--pose-prior-csv` is a diagnostic soft prior that the user has to ask for.
- The world gravity direction is a constant $(0, 0, -g)$, which agrees with a survey frame whose
  z is up (the converter only turns about the vertical).
- The loop-closure pose graph fixes its first node, but only inside its own sub-problem. Its
  output is a starting correction for the loop bundle adjustment, in which the priors act.

Everything else works with control points:

- Earth rate, including `--earth-rate-world` and the horizontal estimate;
- second IMU and the extrinsics chain;
- PLS;
- loop stage with `--lc-tracks`.

## Outputs

- **Log, after reading:** how many points are listed, found, and with a height, and how many
  observations they have.
- **Log, after triangulation:** how many landmarks were triangulated and how many started at the
  survey, and the start-minus-survey offsets (horizontal / vertical rms and max). These offsets
  are the start's drift.
- **Log, every pass (start, and end after the loop stage):** one line `Control points (pass k
  start|end)` with:
  - the number of landmarks;
  - rms and max of the prior residual in metres, horizontal and vertical;
  - rms reprojection error of their observations in px;
  - the cost of the priors and of their observations, and their shares of the total cost.
- **Histogram:** a group of its own, `control-point priors`, with the cost and the distribution of
  $|r|$.
- **`--dump-factor-costs`:** the factor's own kind, `addControlPointPrior`, with the landmark in the
  `track` column.
- **`--verify-jacobians`:** covers the store.
- **`control_points_fit.csv`** in the output folder (and in `pass<k>/` for earlier passes), one row
  per landmark: `point_id,name,x,y,z,dx,dy,dz,n_obs,reproj_rms_px`.
  - `x, y, z`: the estimated world position.
  - `dx, dy, dz`: estimated minus surveyed, `nan` where there is no survey value.
  - `n_obs`: the observations in the problem.
  - `reproj_rms_px`: their rms reprojection error. It uses the rolling-shutter row pose and leaves
    out the parasitic-light time shift.

Without `--control-points` nothing changes: the outputs are byte-identical to the build before it.

## Tests

- `viba/problem/tests/TestControlPointPrior.cpp` checks:
  - the residual;
  - that skipped axes (nan height, unusable sigma) give 0 and a zero Jacobian row;
  - the Jacobian against finite differences;
  - the cost;
  - the store name that the histograms and the dump use.
- The synthetic gauge tests on real data (the estimated positions of ordinary landmarks, shifted or
  rotated, given as a survey) are in the report of the change that introduced the option.
