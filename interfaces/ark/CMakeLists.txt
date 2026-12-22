#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#

add_library(ark_sensor_model
   camera_model/CameraModelParam.cpp
   camera_model/CameraModelParam.h
   camera_model/RandomWalkCov.cpp
   camera_model/RandomWalkCov.h
   extrinsics_model/RandomWalkCov.cpp
   extrinsics_model/RandomWalkCov.h
   imu_model/ImuCalibParam.cpp
   imu_model/ImuCalibParam.h
   imu_model/RandomWalkCov.cpp
   imu_model/RandomWalkCov.h
   preint/PreIntegration.h
   rolling_shutters/RollingShutterData.h
)
set_property(TARGET ark_sensor_model PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(ark_sensor_model calibration viba_common viba_logging imu_types preintegration small_thing)
target_include_directories(ark_sensor_model PUBLIC ".")


add_library(point_observation
   point_observation/PointObservation.h
   point_observation/PointObservationFormat.h
   point_observation/PointObservationReader.cpp
   point_observation/PointObservationReader.h
   point_observation/PointObservationWriter.cpp
   point_observation/PointObservationWriter.h
   point_observation/RawObservationLog.cpp
   point_observation/RawObservationLog.h
)
# the weights of a raw observation log must not depend on the target's fused multiply-add
if(NOT MSVC)
    set_source_files_properties(point_observation/RawObservationLog.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
set_property(TARGET point_observation PROPERTY POSITION_INDEPENDENT_CODE ON)
target_include_directories(point_observation PUBLIC ".")
target_link_libraries(point_observation PRIVATE csv_reader)

# Readers/writers of Aria (factory calibration) and MPS (online calibration, trajectory) files
add_library(aria_io
   aria_io/AriaCalibrationJson.cpp
   aria_io/AriaCalibrationJson.h
   aria_io/MpsReaders.cpp
   aria_io/MpsReaders.h
)
set_property(TARGET aria_io PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(aria_io PUBLIC calibration nlohmann_json::nlohmann_json fmt::fmt PRIVATE csv_reader)
target_include_directories(aria_io PUBLIC ".")


add_library(ark_session_data
    session_data/ImuCalibConversion.cpp
    session_data/SessionData.cpp
    session_data/ImuCalibConversion.h
    session_data/SessionData.h
)
set_property(TARGET ark_session_data PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(ark_session_data ark_sensor_model point_observation aria_io)
target_include_directories(ark_session_data PUBLIC ".")

add_library(ark_io
   io/SaveDeviceTrajectory.cpp
   io/SaveDeviceTrajectory.h
   io/SaveOnlineCalib.cpp
   io/SaveOnlineCalib.h
)
set_property(TARGET ark_io PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(ark_io ark_single_session)
target_include_directories(ark_io PUBLIC ".")


add_executable(ark_vi_ba main_AriaKit_ViBa.cpp)
target_link_libraries (ark_vi_ba ark_io CLI11::CLI11)

# sd_parity (2026-12-10, parity work): SLAM Dunk's batch problem built and solved with VI-BA's optimizer (small_thing);
# a separate binary, ark_vi_ba is unchanged
find_package(Threads REQUIRED)
add_executable(sd_parity sd_parity/SdParity.cpp sd_parity/SdMath.h)
target_link_libraries(sd_parity ${BASPACHO_LIBRARY} small_thing Threads::Threads)


# Check for Graphic context availability
find_package(OpenGL)
if(UNIX AND NOT APPLE)
    # On Linux, we nees to ensure X11 is available for OpenGL/GLX
    find_package(X11)
endif()

set(COMPILE_GUI_APP ${OpenGL_FOUND} AND (NOT UNIX OR APPLE OR X11_FOUND))

if(COMPILE_GUI_APP AND NOT VIBA_NO_GUI)  # viba_ref: GUI disabled with -DVIBA_NO_GUI=ON (no OpenGL here)
    message(STATUS "Everything for building gui library was found.")
    # ImGui + Sokol + ImPlot  library
    add_library(imgui_sokol
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_demo.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${implot_SOURCE_DIR}/implot.cpp
        ${implot_SOURCE_DIR}/implot_items.cpp
        gui/sokol_app_imgui.cpp
    )

    target_include_directories(imgui_sokol PUBLIC
        ${sokol_SOURCE_DIR}
        ${imgui_SOURCE_DIR}
        ${implot_SOURCE_DIR}
    )

    target_compile_definitions(imgui_sokol PUBLIC "ImDrawIdx=unsigned int")
    target_link_libraries(imgui_sokol PUBLIC OpenGL::GL)
    if (APPLE)
        target_link_libraries(imgui_sokol PUBLIC
            "-framework Cocoa"
            "-framework QuartzCore"
            "-framework OpenGL"
        )
        set_source_files_properties(gui/sokol_app_imgui.cpp PROPERTIES
            COMPILE_FLAGS "-x objective-c++"
        )
    elseif(UNIX AND NOT APPLE)
        target_link_libraries(imgui_sokol PUBLIC X11::X11 X11::Xcursor X11::Xi)

        if(TARGET OpenGL::GLX)
            target_link_libraries(imgui_sokol PUBLIC OpenGL::GLX)
        elseif(DEFINED OpenGL_GLX_LIBRARY)
            target_link_libraries(imgui_sokol PUBLIC ${OpenGL_GLX_LIBRARY})
        else()
            message(WARNING "OpenGL GLX library not found.")
        endif()
    endif()

    set_property(TARGET imgui_sokol PROPERTY POSITION_INDEPENDENT_CODE ON)
    add_executable(ark_vi_ba_gui
        main_AriaKit_ViBa_GUI.cpp
        gui/Viewer3D.cpp
        gui/Viewer3D.h
        gui/Geometry.cpp
        gui/Geometry.h
        gui/Camera.h
        gui/Camera.cpp
    )
    target_link_libraries(ark_vi_ba_gui PRIVATE imgui_sokol ark_io CLI11::CLI11 OpenGL::GL)
    target_include_directories(ark_vi_ba_gui PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

    # Enable C++17 for the GUI
    set_property(TARGET ark_vi_ba_gui PROPERTY CXX_STANDARD 17)

    # On macOS, compile as Objective-C++ for Cocoa support

else()
    message(WARNING "OpenGL not found - skipping GUI targets (imgui_sokol, ark_vi_ba_gui)")
endif()
