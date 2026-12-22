/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// --sensitivity-out (docs/sensitivity.md): the sensitivity of the converged open-loop estimate's
// heading rate and scale (and, with control points, its error against the survey) to the weights
// of the cost, by implicit differentiation (viba/problem/Sensitivity.h), written for the offline tool tools/viba_sens.py
// of the main repository; optionally checked against finite differences (re-optimizations with a
// changed hyper-parameter, --sensitivity-fd).

#include <small_thing/Optimizer.h>

#include <functional>
#include <string>

namespace visual_inertial_ba {

class SingleSessionProblem;
class SingleSessionAdapter;

struct SensitivityRunOptions {
  std::string outDir; // --sensitivity-out
  // exact: with the loss's second-order term 2 rho'' u u^T (the derivative of the gradient; default);
  // gn: Gauss-Newton, as the optimizer's iterations (both are always computed, see summary.txt)
  std::string hessian = "exact";
  double damping = 0.0; // first damping tried for the factorization (refinement removes it)
  // finite differences: comma-separated huber:<radius> | visw:<factor> | imuw:<factor>; each one
  // re-optimized from the converged state, against a re-optimization with nothing changed (base)
  std::string fd;
  int fdIterations = 50;
  double fdDamping = 1e-9; // initial damping of those re-optimizations
  // the re-optimizations run all fdIterations (the pass's step stop rule is not applied to them)
  bool fdFullIterations = false;
  double controlPointsSigmaInfl = 1.0; // (for the record)
  // gauge fix of H: none | pos (the first key rig's position anchored) | posyaw (and its rotation
  // about world z) | auto: none with control points, pos when the yaw is observable (horizontal
  // Earth rate: --earth-rate-gps / --earth-rate-world), else posyaw. An anchor is exact for every
  // gauge-invariant quantity (see Sensitivity.h); anchorScale: its stiffness relative to the
  // anchored block's diagonal; gaugeCheck > 0: the lambdas again with the scale x and / it
  std::string gauge = "auto";
  double anchorScale = 1.0;
  double gaugeCheck = 0.0;
  bool hasControlPoints = false;
  bool yawObservable = false;
  // --sensitivity-only: the last pass does not optimize (no scale-knot stages, no iterations): the
  // analysis runs at the state the pass starts from (input trajectory and calibration, points as
  // triangulated and refined at the pass start)
  bool only = false;
  // --sensitivity-groups-ext (1211j): groups_ext.csv, the derivatives split finely (visual factors by
  // observation kind and camera: log weight, log sigma, log loss scale; inertial factors by IMU and
  // block, with the chain to the diagonal sigmas; every other store by sensor and whitened row), as
  // direct sums over the factors (no further solve), with consistency checks against groups.csv
  bool groupsExt = false;
  // --sensitivity-no-factors-csv: factors.csv not written (everything else computed)
  bool noFactorsCsv = false;
  // --sensitivity-nonvisual-dump (1211m, default off): nonvisual.csv, one row per non-visual factor
  // (inertial, walks, priors, ...): group, index, rigs / times, raw error (unweightedError), whitened
  // error, and the precision matrix W (upper triangle, row-major) where the store has one
  bool nonVisualDump = false;
};

// Runs on the converged problem of the pass (before the loop stage). refresh: puts the problem in
// the state the optimizer linearizes at (the pre-step callback without its dump); optimize: one
// optimizer call (the caller counts the calls). The state is restored at the end (variables, loss
// parameters); returns false on an error (message on stderr).
bool runSensitivity(
    SingleSessionProblem& problem,
    SingleSessionAdapter& adapter,
    small_thing::Optimizer& opt,
    const small_thing::Optimizer::Settings& passSettings,
    const SensitivityRunOptions& o,
    const std::function<void()>& refresh,
    const std::function<void(const small_thing::Optimizer::Settings&)>& optimize);

} // namespace visual_inertial_ba
