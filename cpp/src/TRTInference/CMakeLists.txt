message(STATUS "blah = ${CMAKE_CURRENT_SOURCE_DIR}/../../cmake")

set(SRC_FILES
    "InferenceEngine.cpp"
    "InferenceEngine.h"
    "InferenceEngine.inl"
    "Utility.h"
)

if(H2WBC_USE_ORT_BACKEND)
    list(REMOVE_ITEM SRC_FILES "InferenceEngine.cpp")
    list(APPEND SRC_FILES "InferenceEngine_ort.cpp")
endif()

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES ${SRC_FILES})

add_library(TRTInference ${SRC_FILES})

# Explicitly set C++ standard for this library
set_target_properties(TRTInference PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

# Set up include directories
set(CUDA_INCLUDES "")
if(NOT H2WBC_USE_ORT_BACKEND)
    if(CUDAToolkit_FOUND)
        set(CUDA_INCLUDES ${CUDAToolkit_INCLUDE_DIRS})
    elseif(CUDA_INCLUDE_DIR)
        set(CUDA_INCLUDES ${CUDA_INCLUDE_DIR})
    endif()
endif()

target_include_directories(TRTInference
    PRIVATE ${PROJECT_SOURCE_DIR}/src
    PRIVATE ${CUDA_INCLUDES})

if(NOT H2WBC_USE_ORT_BACKEND)
    target_include_directories(TRTInference PRIVATE ${TensorRT_INCLUDE_DIRS})
else()
    target_compile_definitions(TRTInference PUBLIC H2WBC_USE_ORT_BACKEND=1)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(TRTInference PRIVATE -Wno-deprecated-declarations -std=c++20)
endif()

if(H2WBC_USE_ORT_BACKEND)
    target_link_libraries(TRTInference onnxruntime::onnxruntime)
else()
    target_link_libraries(TRTInference ${TensorRT_LIBRARIES} CUDA::cudart)
endif()
