find_package(GTest REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_executable(drawremake_unit_tests
    unit/test_contact_classifier.cpp
    unit/test_frame_sources.cpp
    unit/test_gradient_pen_tracker.cpp
    unit/test_homography.cpp
    unit/test_ink_engine.cpp
    unit/test_ink_persistence_verifier.cpp
    unit/test_jsonl.cpp
    unit/test_model_pen_tracker.cpp
    unit/test_one_euro_filter.cpp
    unit/test_paper_tracker.cpp
    unit/test_pen_tracker.cpp
    unit/test_replay_pipeline.cpp
    unit/test_telemetry.cpp
)

target_link_libraries(drawremake_unit_tests
    PRIVATE
        DrawRemake::core
        GTest::gtest_main
        ${OpenCV_LIBS}
)

target_include_directories(drawremake_unit_tests PRIVATE ${OpenCV_INCLUDE_DIRS})

target_compile_features(drawremake_unit_tests PRIVATE cxx_std_20)

include(GoogleTest)
gtest_discover_tests(drawremake_unit_tests)

add_test(
    NAME replay_cli_golden
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/golden/replay_cli_test.py
            --exe $<TARGET_FILE:drawremake_replay>
            --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-work
)


add_test(
    NAME contact_eval_golden
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/golden/contact_eval_test.py
            --exe $<TARGET_FILE:drawremake_replay>
            --evaluator ${CMAKE_CURRENT_SOURCE_DIR}/../tools/evaluate/contact_eval.py
            --workdir ${CMAKE_CURRENT_BINARY_DIR}/contact-eval-work
)

add_test(
    NAME perf_cli_smoke
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/perf/perf_cli_test.py
            --exe $<TARGET_FILE:drawremake_perf>
)

add_test(
    NAME tip_eval_golden
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/golden/tip_eval_test.py
            --evaluator ${CMAKE_CURRENT_SOURCE_DIR}/../tools/evaluate/tip_eval.py
)

add_test(
    NAME contact_eval_metrics_unit
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/unit/contact_eval_metrics_test.py
            --module ${CMAKE_CURRENT_SOURCE_DIR}/../tools/evaluate/contact_eval.py
)

add_test(
    NAME train_dataset_integrity
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/unit/train_dataset_test.py
            --dataset ${CMAKE_CURRENT_SOURCE_DIR}/../tools/train/dataset.py
)

add_test(
    NAME train_provenance_and_eval_unit
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/unit/train_integrity_test.py
            --train ${CMAKE_CURRENT_SOURCE_DIR}/../tools/train/train.py
)

add_test(
    NAME annotation_coverage_unit
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/unit/annotation_coverage_test.py
            --module ${CMAKE_CURRENT_SOURCE_DIR}/../tools/annotate/coverage.py
)

add_test(
    NAME model_artifacts_unit
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/unit/model_artifacts_test.py
            --module ${CMAKE_CURRENT_SOURCE_DIR}/../tools/ci/model_artifacts.py
)

add_test(
    NAME model_manifest_integrity
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/../tools/ci/validate_models.py
            ${CMAKE_CURRENT_SOURCE_DIR}/../models
)

if(DRAWREMAKE_ONNXRUNTIME_ROOT)
    add_test(
        NAME onnx_models_smoke
        COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/../tools/ci/smoke_onnx_models.py
                --exe $<TARGET_FILE:drawremake_onnx_smoke>
                --root ${CMAKE_CURRENT_SOURCE_DIR}/../models
    )
endif()
