/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <small_thing/Optimizer.h>
#include <unordered_set>

namespace visual_inertial_ba {

// run point refinement (using factor introspection); the points in skip are left as they are
void refinePoints(
    small_thing::Optimizer& opt,
    bool muted = false,
    const std::unordered_set<const small_thing::VarBase*>& skip = {});

} // namespace visual_inertial_ba
