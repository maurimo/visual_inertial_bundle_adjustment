# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

# NOTE: we define one target per interface, not an issue at this time

# problem, built with ark interface
add_library(ark_problem
    Histograms.h
    LoopBundle.h
    PointRefinement.h
    Sensitivity.h
    SingleSessionProblem.h
    Types.h
    VisualFactorRelative.h
    Histograms.cpp
    InertialFactor.cpp
    LoopBundle.cpp
    LoopProblem.cpp
    OmegaPriorFactor.cpp
    PointRefinement.cpp
    PriorFactor.cpp
    RandomWalkFactor.cpp
    Sensitivity.cpp
    SingleSessionProblem.cpp
    ThermalGroupFactors.cpp
    VisualFactor.cpp
)
set_property(TARGET ark_problem PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(ark_problem ark_sensor_model imu_types small_thing viba_common)
target_include_directories(ark_problem PUBLIC "../..")

if(VIBA_BUILD_TESTS)
  add_subdirectory(tests)
endif()
