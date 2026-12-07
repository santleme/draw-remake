target_sources(drawremake_core
    PRIVATE
        app/replay_pipeline.cpp
        capture/opencv_frame_adapter.cpp
        capture/synthetic_frame_source.cpp
        capture/video_file_frame_source.cpp
        contact/contact_classifier.cpp
        core/homography.cpp
        core/jsonl.cpp
        ink/ink_engine.cpp
        paper/edge_quad_tracker.cpp
        paper/paper_tracker.cpp
        render/diagnostic_image_renderer.cpp
        telemetry/telemetry.cpp
        tracking/gradient_pen_tracker.cpp
        tracking/model_pen_tracker.cpp
        tracking/pen_detector.cpp
        tracking/pen_tracker.cpp
)

if(DRAWREMAKE_ONNXRUNTIME_ROOT)
    find_library(ONNXRUNTIME_LIBRARY onnxruntime HINTS ${DRAWREMAKE_ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
    target_sources(drawremake_core PRIVATE tracking/onnx_tip_model.cpp)
    target_include_directories(drawremake_core SYSTEM PRIVATE ${DRAWREMAKE_ONNXRUNTIME_ROOT}/include)
    target_link_libraries(drawremake_core PRIVATE ${ONNXRUNTIME_LIBRARY})
    target_compile_definitions(drawremake_core PUBLIC DRAWREMAKE_HAS_ONNX)

    add_executable(drawremake_onnx_smoke app/onnx_smoke_main.cpp)
    target_compile_features(drawremake_onnx_smoke PRIVATE cxx_std_20)
    target_include_directories(drawremake_onnx_smoke SYSTEM PRIVATE ${DRAWREMAKE_ONNXRUNTIME_ROOT}/include)
    target_link_libraries(drawremake_onnx_smoke PRIVATE ${ONNXRUNTIME_LIBRARY})
endif()

add_executable(drawremake_replay app/replay_main.cpp)
target_link_libraries(drawremake_replay PRIVATE DrawRemake::core)

add_executable(drawremake_perf app/perf_main.cpp)
target_link_libraries(drawremake_perf PRIVATE DrawRemake::core)

add_executable(drawremake_gradient_eval app/gradient_eval_main.cpp)
target_link_libraries(drawremake_gradient_eval PRIVATE DrawRemake::core)
