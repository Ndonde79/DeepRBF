add_executable(test_native test_native.cpp)
target_link_libraries(test_native PRIVATE deeprbf_core)
if(_HAVE_SCALFMM)
  target_compile_definitions(test_native PRIVATE DEEPRBF_TEST_REAL_SCALFMM=1)
endif()
add_test(NAME native_regressions COMMAND test_native)
# MKL builds: sequential threading layer, as the Python runtime (no libiomp5md.dll dependency)
set_tests_properties(native_regressions PROPERTIES ENVIRONMENT "MKL_THREADING_LAYER=SEQUENTIAL")
if(DEEPRBF_BUILD_PYTHON)
add_test(NAME numerical_regressions COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_regression.py")
set_tests_properties(numerical_regressions PROPERTIES ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/module;OMP_NUM_THREADS=4")



endif()

add_executable(test_rbf_exact test_rbf_exact.cpp)
target_link_libraries(test_rbf_exact PRIVATE deeprbf_core)
add_test(NAME rbf_interpolation_exactitude COMMAND test_rbf_exact)

add_executable(test_native_kriging test_native_kriging.cpp)
target_link_libraries(test_native_kriging PRIVATE deeprbf_core)
add_test(NAME native_ordinary_kriging_exactitude COMMAND test_native_kriging)

add_executable(test_native_covariance_anisotropy test_native_covariance_anisotropy.cpp)
target_link_libraries(test_native_covariance_anisotropy PRIVATE deeprbf_core)
add_test(NAME native_covariance_anisotropy COMMAND test_native_covariance_anisotropy)







add_executable(test_native_spatial_validation test_native_spatial_validation.cpp)
target_include_directories(test_native_spatial_validation PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME native_spatial_validation_no_leakage COMMAND test_native_spatial_validation)

add_executable(test_grouped_spatial_validation test_grouped_spatial_validation.cpp)
target_include_directories(test_grouped_spatial_validation PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME grouped_drillhole_spatial_validation COMMAND test_grouped_spatial_validation)



add_executable(test_directional_variogram test_directional_variogram.cpp)
target_include_directories(test_directional_variogram PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME native_directional_variogram COMMAND test_directional_variogram)
add_executable(test_cross_variogram test_cross_variogram.cpp)
target_include_directories(test_cross_variogram PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME native_directional_cross_variogram COMMAND test_cross_variogram)

add_executable(test_lmc_psd test_lmc_psd.cpp)
target_include_directories(test_lmc_psd PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test_lmc_psd PRIVATE Eigen3::Eigen)
add_test(NAME native_lmc_psd_validation COMMAND test_lmc_psd)

add_executable(test_lmc_covariance_fit test_lmc_covariance_fit.cpp)
target_link_libraries(test_lmc_covariance_fit PRIVATE deeprbf_core)
add_test(NAME native_lmc_covariance_recovery COMMAND test_lmc_covariance_fit)
add_executable(test_lmc_covariance_contract test_lmc_covariance_contract.cpp)
target_link_libraries(test_lmc_covariance_contract PRIVATE deeprbf_core)
add_test(NAME native_lmc_covariance_contract COMMAND test_lmc_covariance_contract)

add_executable(test_continuous_cokriging_anisotropy test_continuous_cokriging_anisotropy.cpp)
target_link_libraries(test_continuous_cokriging_anisotropy PRIVATE deeprbf_core)
add_test(NAME continuous_cokriging_anisotropy COMMAND test_continuous_cokriging_anisotropy)

add_executable(test_lmc_joint_fit test_lmc_joint_fit.cpp)
target_link_libraries(test_lmc_joint_fit PRIVATE deeprbf_core)
add_test(NAME native_lmc_joint_fit COMMAND test_lmc_joint_fit)

# DeepRBF 4.0 core (header-only, include/deeprbf4) against the Python reference.
if(WIN32)
    set(_deeprbf_pathsep "\\;")
else()
    set(_deeprbf_pathsep ":")
endif()
# 4.0.1: DeepRBF 4.0 core on the 3.5 engine (was compiled only by hand; audit section 08). The large case
# (4,400 points, iterative DDM + H-matrix vs dense) is registered separately so it can be excluded with -LE large.
add_executable(test_deeprbf4_engine test_deeprbf4_engine.cpp)
target_link_libraries(test_deeprbf4_engine PRIVATE deeprbf_core)
target_include_directories(test_deeprbf4_engine PRIVATE "${PROJECT_SOURCE_DIR}/include")
add_test(NAME deeprbf4_engine_bridge COMMAND test_deeprbf4_engine)
add_test(NAME deeprbf4_engine_bridge_large COMMAND test_deeprbf4_engine large)
set_tests_properties(deeprbf4_engine_bridge_large PROPERTIES LABELS large TIMEOUT 1800)

add_executable(test_uncertainty_core uncertainty/test_core.cpp)
target_include_directories(test_uncertainty_core PRIVATE "${PROJECT_SOURCE_DIR}/include/deeprbf4")
if(_HAVE_OPENMP)
    target_link_libraries(test_uncertainty_core PRIVATE OpenMP::OpenMP_CXX)
endif()
if(Python3_EXECUTABLE)
    set(_unc_case "${CMAKE_CURRENT_BINARY_DIR}/uncertainty_case.txt")
    add_test(NAME uncertainty_export_case
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/uncertainty/export_case.py" "${_unc_case}")
    set_tests_properties(uncertainty_export_case PROPERTIES FIXTURES_SETUP uncertainty_case
        ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/module${_deeprbf_pathsep}${PROJECT_SOURCE_DIR};DEEPRBF_MODULE_DIR=${CMAKE_BINARY_DIR}/module")
    add_test(NAME uncertainty_core_vs_reference COMMAND test_uncertainty_core "${_unc_case}")
    set_tests_properties(uncertainty_core_vs_reference PROPERTIES FIXTURES_REQUIRED uncertainty_case)
endif()
