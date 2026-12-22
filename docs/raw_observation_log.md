# Observations from a causal estimator's raw log

`--raw-obs` reads the observations from the log a causal estimator writes while it runs, in place of
`session_observations.csv` and `obs_kinds.csv`. Those two files are a filtered, re-indexed and whitened copy of the
same log, and by far the largest part of an input folder. With the option they are not needed; everything else of the
input folder is (trajectory, calibrations, IMU samples and noise, exposures). Without the option nothing changes.

## Options

| option | default | meaning |
|---|---|---|
| `--raw-obs FILE` | off | the log; a `.zst` file is read through a `zstd -dc` child process |
| `--raw-obs-frames FILE` | required | the frame table |
| `--raw-obs-focal S` | required | focal [px] of the ideal image plane on which the estimator whitens its residuals |
| `--raw-obs-sigma-px` | 0.3 | sigma [px] on that plane |
| `--raw-obs-used-only` | off | only rows of code 1 or 4 |
| `--raw-obs-every N` | 1 | only frames whose `line_causal` is a multiple of N, and those marked `keep` |
| `--raw-obs-skip-ids FILE` | none | point ids to leave out |
| `--raw-obs-min-rigs K` | 1 | only points seen in at least K key rigs |
| `--raw-obs-ties FILE` | off | tie tracks, one landmark each (below); needs `--raw-obs-skip-ids` |
| `--raw-obs-tie-sigma-factor` | 1.45 | factor on the sigma of the tie rows |
| `--raw-obs-tie-used-only` | off | of the tie rows only role 1, and role 0 with code 1 or 4 |
| `--raw-obs-tie-gate-px` | 0 (none) | gate of the tie tracks after triangulation, in place of `--triang-inlier-px` |

`--obs-checksum` prints the number and a checksum of the observations as loaded, from either source, and
`--dump-observations FILE` writes them as csv.

## Files

**Log**: `frame id camera px py kind code [h00 h01 h11]`, blank-separated, one row per observation. `frame`: the
estimator's frame number. `camera`: index in `vrs_source_info.json`. `kind`: 0 corner, 1 photometric, 2 found again
(what `obs_kinds.csv` holds). `code`: 1 linearized, 2 gated, 3 behind the camera, 4 still raw in the window at the end,
0 never offered. The last three columns are not read (see below).

**Frame table**: `frame t_ns line_causal line_smoothed [skip_cameras [keep]]`, frames 0, 1, 2, ... without holes, `#` starts a
comment. `line_causal`: 0-based line of the frame in the causal trajectory, -1 without one (the frame is not used). It
is the index `--raw-obs-every` counts in, not the frame number: the trajectory begins after the start-up, so the two
differ. `skip_cameras`: bit k set leaves out the observations of camera k at this frame (e.g. an RGB image whose time
does not follow the one time offset of the camera). `keep`: 1 makes the frame a candidate whatever N.

**Ids to skip**: one id per line, or a tie log, of which the second field of every line with six fields counts.

## Which rows become observations

In the order of the log: used rows (with the flag), ids not to skip, frames that are key rigs (`t_ns / 1000` is a
timestamp of the input's trajectory, and the N-th frame rule), cameras of the input that are not skipped at the frame,
the first of rows with the same frame, point and camera, points in enough key rigs. One log line gives the count of
each. The capture time is `t_ns / 1000`.

## Weights

The estimator measures residuals on an ideal image plane with one focal `S` for all cameras,
`z = S g(theta) d`, with `theta` the angle of the ray to the axis, `d` its direction in the image and
`g = theta (1 + 0.01 theta^2 - 0.002 theta^4)`, and gives them the sigma `--raw-obs-sigma-px`. In pixels of the recorded
image that is a full 2x2 square root information,

    sqrtH = w S / sigma * d(g(theta) d) / d(pixel)

at the measured pixel, with the factory intrinsics (`factory_calibration.json`). `w` is 1 for the SLAM cameras and
`f_rgb / (2 S)` for `camera-rgb`, which is tracked on the image at half size.

**Exactness.** The derivative is a central difference of 1e-3 px, and the result is rounded to 8 significant digits, as
in the csv inputs. Operations, their order and the rounding are kept the same on purpose, so that an input read from
the log and one converted to csv give the same floats; the file is compiled without fused multiply-add for that.

## Tie tracks

A causal estimator can keep old rigs of the same recording and tie the present to them when a feature is seen again
minutes later. `--raw-obs-ties` reads those as ordinary landmarks. File: `track frame cam px py sigma role code ...`
(further columns are ignored), pixels of the recorded image, frames as in the log. Role 1: the feature's pixel in the old
rig; role 0: a later observation, with its use code. The point id is 1000000000 + track, the kind 0, the weight the one
above with `w / sigma` replaced by `1 / (factor * sigma of the row)`; the observations follow those of the log.

- **The log has the same measurements** under other ids: they must be left out with `--raw-obs-skip-ids`.
- **Key rigs.** A row at a frame that is no key rig is dropped and counted, pixels in old rigs separately: without its
  old rig a track ties nothing. With N > 1 the input should therefore have the frames of the ties as key rigs and mark
  them `keep` in the frame table.
- **Gate.** Every track is triangulated from the start trajectory, and `--triang-inlier-px` then drops the observations a
  few pixels off. For visits minutes apart that is wrong: if the trajectory drifted in between, the point fits one
  visit and the other, the tie, would be cut off without notice. Tie tracks keep every observation that projects,
  unless `--raw-obs-tie-gate-px` is set, and the robust loss judges them. The log line `Tie tracks:` of the point
  initialization counts landmarks, observations, those beyond the ordinary gate, and the tracks lost.
- A landmark seen minutes apart couples key rigs minutes apart: more fill in the direct solver's factor, and longer
  drift-knot intervals (no track may span more than two).
- **A simpler model than the estimator's.** There, each time the feature comes back a new point is made whose
  bearing in the old rig is exact and whose inverse distance is free; here it is one landmark with noise on every pixel.
  Copying that model would take: one landmark per value of the file's column `point` in place of `track`; a point
  parametrization with one degree of freedom (inverse distance along a fixed bearing, hosted in the old rig, which must
  not be the middle rig as for ordinary points); visual factors with the 1D point Jacobian, or the 3D inverse-depth
  point with its two bearing coordinates held by a stiff prior; a prior on the inverse distance where only one camera
  of the old rig saw the feature; and the drift knots between the old rig and the later ones as for any long track.

## The logged Hessian

`h00 h01 h11` is the information matrix of the photometric alignment with respect to the pixel (0 for corners). It is
not used. Using it as the weight would take: a scale from the alignment's units to pixels^-2 (from the residuals, per
camera), a floor and a ceiling on its eigenvalues (whether the alignment's own noise model is calibrated is
not known), the isotropic weight for the rows without one, and the loss radius chosen again, since it counts in units of
the whitened residual. The square root itself is a 2x2 Cholesky factor.

## Not supported

`--lc-joint-passes` (it appends the loop tracks to `session_observations.csv`) is refused. Observations of other
sources cannot be added to a log's. With `--num-passes` the log is read again in every pass.
