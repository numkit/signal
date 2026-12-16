cmake_minimum_required(VERSION 3.20)
project(numkit_signal CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(NUMKIT_WITH_SIMD "Enable Highway SIMD acceleration" ON)
option(NUMKIT_BUILD_TESTS "Build GoogleTest suite" OFF)
option(NUMKIT_BUILD_C_TESTS "Build standalone C-ABI GoogleTest suite" OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_NUMKIT_TOP_BUILD_TESTS ${NUMKIT_BUILD_TESTS})
    set(NUMKIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
endif()

include(FetchContent)

# Fast-path: reuse prebuilt foundation libraries from ../numkit/build when available
set(_numkit_prebuilt_dir "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build")
find_library(_numkit_lib_value NAMES numkit_value PATHS "${_numkit_prebuilt_dir}/_deps/engine_value" "${_numkit_prebuilt_dir}/_deps/engine_value/Release" NO_DEFAULT_PATH)
find_library(_numkit_lib_sys   NAMES numkit_sys   PATHS "${_numkit_prebuilt_dir}/_deps/engine_sys"   "${_numkit_prebuilt_dir}/_deps/engine_sys/Release"   NO_DEFAULT_PATH)
find_library(_numkit_lib_hwy   NAMES hwy          PATHS "${_numkit_prebuilt_dir}/_deps/highway-build" "${_numkit_prebuilt_dir}/_deps/highway-build/Release" NO_DEFAULT_PATH)

if(NOT TARGET numkit_value AND _numkit_lib_value AND _numkit_lib_sys AND _numkit_lib_hwy AND EXISTS "${_numkit_prebuilt_dir}/_deps/highway-src/hwy/highway.h")
    message(STATUS "Using prebuilt foundation libraries from ${_numkit_prebuilt_dir}")
    add_library(numkit_value STATIC IMPORTED GLOBAL)
    set_target_properties(numkit_value PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_value}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../value/include"
    )
    add_library(numkit::value ALIAS numkit_value)

    add_library(numkit_sys STATIC IMPORTED GLOBAL)
    set_target_properties(numkit_sys PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_sys}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../sys/include"
        INTERFACE_LINK_LIBRARIES "numkit_value"
    )
    add_library(numkit::sys ALIAS numkit_sys)

    add_library(hwy STATIC IMPORTED GLOBAL)
    set_target_properties(hwy PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_hwy}"
        INTERFACE_INCLUDE_DIRECTORIES "${_numkit_prebuilt_dir}/_deps/highway-src"
    )
endif()

# Dependency: numkit/value
if(NOT TARGET numkit_value)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/CMakeLists.txt")
        message(STATUS "Using local numkit/value from ${CMAKE_CURRENT_SOURCE_DIR}/../value")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../value" _deps/engine_value)
    else()
        FetchContent_Declare(
            numkit_value
            GIT_REPOSITORY https://github.com/numkit/value.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_value)
    endif()
endif()

if(NOT TARGET numkit_value_c AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/src/c_api.cpp")
    add_library(numkit_value_c SHARED "${CMAKE_CURRENT_SOURCE_DIR}/../value/src/c_api.cpp")
    add_library(numkit::value_c ALIAS numkit_value_c)
    target_compile_definitions(numkit_value_c PRIVATE NUMKIT_VALUE_C_BUILD=1)
    target_link_libraries(numkit_value_c PUBLIC numkit_value)
endif()

# Dependency: numkit/sys
if(NOT TARGET numkit_sys)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../sys/CMakeLists.txt")
        message(STATUS "Using local numkit/sys from ${CMAKE_CURRENT_SOURCE_DIR}/../sys")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/engine_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
    endif()
endif()

# Dependency: stem::signal
if(NOT TARGET stem::signal)
    find_package(stem_signal QUIET CONFIG)
    if(TARGET stem::stem_signal AND NOT TARGET stem::signal)
        add_library(stem::signal ALIAS stem::stem_signal)
    endif()
endif()
if(NOT TARGET stem::signal)
    set(STEM_SIGNAL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_SIGNAL)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/signal/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_SIGNAL "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/signal" CACHE PATH "Local stem_signal checkout")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/signal/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_SIGNAL "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/signal" CACHE PATH "Local stem_signal checkout")
        endif()
    endif()
    FetchContent_Declare(
        stem_signal
        GIT_REPOSITORY https://github.com/stemcpp/signal.git
        GIT_TAG        7b55ba33dbe33b3e4a3e40db6b0725e9b8809761
    )
    FetchContent_MakeAvailable(stem_signal)
endif()

# Dependency: stem::poly (zero-STL polynomial numerical kernels)
if(NOT TARGET stem::poly)
    find_package(stem_poly QUIET CONFIG)
    if(TARGET stem::stem_poly AND NOT TARGET stem::poly)
        add_library(stem::poly ALIAS stem::stem_poly)
    endif()
endif()
if(NOT TARGET stem::poly)
    set(STEM_POLY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_POLY)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/poly/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_POLY "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/poly" CACHE PATH "Local stem_poly checkout")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/poly/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_POLY "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/poly" CACHE PATH "Local stem_poly checkout")
        endif()
    endif()
    FetchContent_Declare(
        stem_poly
        GIT_REPOSITORY https://github.com/stemcpp/poly.git
        GIT_TAG        19ced6cd40514f609815fb275b015a35a495fefb
    )
    FetchContent_MakeAvailable(stem_poly)
endif()

# Dependency: stem::specfun (zero-STL special functions)
if(NOT TARGET stem::specfun)
    find_package(stem_specfun QUIET CONFIG)
    if(TARGET stem::stem_specfun AND NOT TARGET stem::specfun)
        add_library(stem::specfun ALIAS stem::stem_specfun)
    endif()
endif()
if(NOT TARGET stem::specfun)
    set(STEM_SPECFUN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(STEM_SPECFUN_WITH_HIGHWAY ${NUMKIT_WITH_SIMD} CACHE BOOL "" FORCE)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_SPECFUN)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/specfun/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_SPECFUN "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/specfun" CACHE PATH "Local stem_specfun checkout")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/specfun/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_STEM_SPECFUN "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/specfun" CACHE PATH "Local stem_specfun checkout")
        endif()
    endif()
    FetchContent_Declare(
        stem_specfun
        GIT_REPOSITORY https://github.com/stemcpp/specfun.git
        GIT_TAG        76d8c84560169d99bbebc43bf99e3f1c531e977d
    )
    FetchContent_MakeAvailable(stem_specfun)
endif()

set(SIGNAL_SOURCES
    src/buffer_shiftdata.cpp
    src/c_api.cpp
    src/convolution.cpp
    src/dsp_system_delay_plot.cpp
    src/dsp_system_filters.cpp
    src/filter_conversions.cpp
    src/filter_conversions_ss.cpp
    src/filter_design_analog.cpp
    src/filter_design_fir.cpp
    src/filter_design_iir.cpp
    src/filter_predicates.cpp
    src/filter_responses.cpp
    src/measurements_peaks_db.cpp
    src/measurements_pulse.cpp
    src/measurements_sigroi.cpp
    src/measurements_utils_vib.cpp
    src/module.cpp
    src/multirate.cpp
    src/parametric_ar.cpp
    src/parametric_modeling.cpp
    src/quantizers_poly.cpp
    src/smoothing.cpp
    src/sos_spec_filtering.cpp
    src/spectral_metrics.cpp
    src/spectral_psd.cpp
    src/spectral_tones.cpp
    src/time_frequency.cpp
    src/transforms_dct_fwht.cpp
    src/transforms_extras.cpp
    src/transforms_hilbert_goertzel.cpp
    src/waveform_generation.cpp
    src/windows.cpp
)

# Shared plugin module
add_library(numkit_signal SHARED ${SIGNAL_SOURCES})
add_library(numkit::signal ALIAS numkit_signal)

target_compile_definitions(numkit_signal PRIVATE NUMKIT_PLUGIN_BUILD=1)

target_include_directories(numkit_signal
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_signal
    PUBLIC numkit_value numkit_sys numkit_dsp numkit_value_c
    PRIVATE stem::signal stem::poly stem::specfun
)
if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_signal PUBLIC NUMKIT_WITH_SIMD=1)
endif()
if(APPLE)
    set_target_properties(numkit_signal PROPERTIES
        BUILD_RPATH "@loader_path;@loader_path/..;@loader_path/../../lib;@loader_path/../../../lib"
        INSTALL_RPATH "@loader_path;@loader_path/../lib"
    )
elseif(UNIX)
    set_target_properties(numkit_signal PROPERTIES
        BUILD_RPATH "$ORIGIN;$ORIGIN/..;$ORIGIN/../../lib;$ORIGIN/../../../lib"
        INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib"
    )
endif()

if(MSVC)
    target_compile_options(numkit_signal PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_signal PRIVATE -Wall -Wextra -fPIC)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(NUMKIT_BUILD_TESTS ${_NUMKIT_TOP_BUILD_TESTS} CACHE BOOL "" FORCE)
endif()

if(NUMKIT_BUILD_TESTS AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    enable_testing()
    if(NOT TARGET numkit)
        if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/Release/numkit.lib")
            add_library(numkit STATIC IMPORTED)
            set_target_properties(numkit PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/Release/numkit.lib"
                INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/include"
                INTERFACE_LINK_LIBRARIES "numkit_value;numkit_sys"
            )
        else()
            set(NUMKIT_BUILD_CLI OFF CACHE BOOL "" FORCE)
            set(NUMKIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../engine/CMakeLists.txt")
                add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../engine" _deps/engine)
            else()
                FetchContent_Declare(
                    numkit_engine
                    GIT_REPOSITORY https://github.com/numkit/engine.git
                    GIT_TAG main
                )
                FetchContent_MakeAvailable(numkit_engine)
            endif()
            set(NUMKIT_BUILD_TESTS ON CACHE BOOL "" FORCE)
        endif()
    endif()

    if(NOT TARGET GTest::gtest_main)
        if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest_main.lib")
            add_library(GTest::gtest STATIC IMPORTED)
            set_target_properties(GTest::gtest PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest.lib"
                INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../engine/build/_deps/googletest-src/googletest/include"
            )
            add_library(GTest::gtest_main STATIC IMPORTED)
            set_target_properties(GTest::gtest_main PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest_main.lib"
                INTERFACE_LINK_LIBRARIES "GTest::gtest"
            )
        else()
            set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
            set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
            set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../engine/build/_deps/googletest-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_GOOGLETEST "${CMAKE_CURRENT_SOURCE_DIR}/../engine/build/_deps/googletest-src" CACHE PATH "" FORCE)
            endif()
            FetchContent_Declare(
                googletest
                GIT_REPOSITORY https://github.com/google/googletest.git
                GIT_TAG v1.14.0
            )
            FetchContent_MakeAvailable(googletest)
        endif()
    endif()

    file(GLOB SIGNAL_TEST_SOURCES "tests/*_test.cpp")
    add_executable(numkit_signal_test ${SIGNAL_TEST_SOURCES})
    target_include_directories(numkit_signal_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(numkit_signal_test PRIVATE
        numkit_signal
        numkit
        GTest::gtest_main
    )
    add_dependencies(numkit_signal_test numkit_signal)
    if(MSVC)
        target_compile_options(numkit_signal_test PRIVATE /W3 /MP /bigobj)
    endif()
    add_test(NAME numkit_signal_test COMMAND numkit_signal_test)
endif()

if(NUMKIT_BUILD_C_TESTS OR NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()
    add_executable(numkit_signal_c_test tests/c_api/signal_c_api.cpp)
    target_link_libraries(numkit_signal_c_test PRIVATE numkit_signal GTest::gtest_main)
    add_test(NAME numkit_signal_c_test COMMAND numkit_signal_c_test)
endif()
