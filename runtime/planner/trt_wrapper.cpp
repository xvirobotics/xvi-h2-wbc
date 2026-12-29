// Lightweight TensorRT C++ wrapper for static-shape H2 Locomotion Planner ONNX planner.
// Exposes a minimal C ABI consumed via ctypes by runtime/planner/onnx_planner.py so
// planner_bridge runs GPU TensorRT FP16 inference without requiring PyTorch or
// CUDA-enabled onnxruntime wheels on Jetson AGX Thor.
#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <vector>

namespace {

class QuietLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kERROR) {
      std::fprintf(stderr, "[PLANNER-TRT] %s\n", msg);
    }
  }
};

QuietLogger g_logger;

struct TrtHandle {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> ctx;
  cudaStream_t stream = nullptr;
  std::mutex mu;

  void* d_context_qpos = nullptr;
  void* d_target_qpos = nullptr;
  void* d_has_global_root = nullptr;
  void* d_has_local_root = nullptr;
  void* d_has_local_poses = nullptr;
  void* d_allowed_tokens = nullptr;
  void* d_pred_qpos = nullptr;
  void* d_pred_num_tokens = nullptr;
  void* d_pred_foot_contacts = nullptr;

  ~TrtHandle() {
    void* ptrs[] = {
        d_context_qpos,
        d_target_qpos,
        d_has_global_root,
        d_has_local_root,
        d_has_local_poses,
        d_allowed_tokens,
        d_pred_qpos,
        d_pred_num_tokens,
        d_pred_foot_contacts,
    };
    for (void* p : ptrs) {
      if (p) cudaFree(p);
    }
    if (stream) cudaStreamDestroy(stream);
  }
};

}  // namespace

extern "C" {

void* h2wbc_planner_trt_create(const char* engine_path) {
  if (!engine_path) return nullptr;
  std::ifstream ifs(engine_path, std::ios::binary | std::ios::ate);
  if (!ifs) return nullptr;
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) return nullptr;
  ifs.seekg(0, std::ios::beg);
  std::vector<char> blob(static_cast<size_t>(sz));
  if (!ifs.read(blob.data(), sz)) return nullptr;

  auto h = std::make_unique<TrtHandle>();
  h->runtime.reset(nvinfer1::createInferRuntime(g_logger));
  if (!h->runtime) return nullptr;
  h->engine.reset(h->runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!h->engine) return nullptr;
  h->ctx.reset(h->engine->createExecutionContext());
  if (!h->ctx) return nullptr;
  if (cudaStreamCreate(&h->stream) != cudaSuccess) return nullptr;

  if (cudaMalloc(&h->d_context_qpos, 4 * 38 * sizeof(float)) != cudaSuccess) return nullptr;
  if (cudaMalloc(&h->d_target_qpos, 4 * 38 * sizeof(float)) != cudaSuccess) return nullptr;
  if (cudaMalloc(&h->d_has_global_root, 8 * sizeof(int32_t)) != cudaSuccess) return nullptr;
  if (cudaMalloc(&h->d_has_local_root, 8 * sizeof(int32_t)) != cudaSuccess) return nullptr;
  if (cudaMalloc(&h->d_has_local_poses, 8 * sizeof(int32_t)) != cudaSuccess) return nullptr;
  if (cudaMalloc(&h->d_allowed_tokens, 11 * sizeof(int32_t)) != cudaSuccess) return nullptr;
  if (cudaMalloc(&h->d_pred_qpos, 64 * 38 * sizeof(float)) != cudaSuccess) return nullptr;
  if (cudaMalloc(&h->d_pred_num_tokens, 1 * sizeof(int32_t)) != cudaSuccess) return nullptr;
  if (cudaMalloc(&h->d_pred_foot_contacts, 64 * 4 * sizeof(float)) != cudaSuccess) return nullptr;

  bool bound = true;
  bound &= h->ctx->setTensorAddress("context_qpos", h->d_context_qpos);
  bound &= h->ctx->setTensorAddress("target_qpos", h->d_target_qpos);
  bound &= h->ctx->setTensorAddress("has_global_root_values", h->d_has_global_root);
  bound &= h->ctx->setTensorAddress("has_local_root_values", h->d_has_local_root);
  bound &= h->ctx->setTensorAddress("has_local_poses", h->d_has_local_poses);
  bound &= h->ctx->setTensorAddress("allowed_pred_num_tokens", h->d_allowed_tokens);
  bound &= h->ctx->setTensorAddress("pred_qpos", h->d_pred_qpos);
  bound &= h->ctx->setTensorAddress("pred_num_tokens", h->d_pred_num_tokens);
  bound &= h->ctx->setTensorAddress("pred_foot_contacts", h->d_pred_foot_contacts);
  if (!bound) return nullptr;

  return h.release();
}

int h2wbc_planner_trt_infer(void* handle,
                   const float* context_qpos,
                   const float* target_qpos,
                   const int32_t* has_global_root,
                   const int32_t* has_local_root,
                   const int32_t* has_local_poses,
                   const int32_t* allowed_tokens,
                   float* pred_qpos,
                   int32_t* pred_num_tokens,
                   float* pred_foot_contacts) {
  auto* h = static_cast<TrtHandle*>(handle);
  if (!h) return -1;
  std::lock_guard<std::mutex> lock(h->mu);

  if (cudaMemcpyAsync(h->d_context_qpos, context_qpos, 4 * 38 * sizeof(float),
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) return -10;
  if (cudaMemcpyAsync(h->d_target_qpos, target_qpos, 4 * 38 * sizeof(float),
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) return -11;
  if (cudaMemcpyAsync(h->d_has_global_root, has_global_root, 8 * sizeof(int32_t),
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) return -12;
  if (cudaMemcpyAsync(h->d_has_local_root, has_local_root, 8 * sizeof(int32_t),
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) return -13;
  if (cudaMemcpyAsync(h->d_has_local_poses, has_local_poses, 8 * sizeof(int32_t),
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) return -14;
  if (cudaMemcpyAsync(h->d_allowed_tokens, allowed_tokens, 11 * sizeof(int32_t),
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) return -15;

  if (!h->ctx->enqueueV3(h->stream)) return -20;

  if (cudaMemcpyAsync(pred_qpos, h->d_pred_qpos, 64 * 38 * sizeof(float),
                      cudaMemcpyDeviceToHost, h->stream) != cudaSuccess) return -30;
  if (cudaMemcpyAsync(pred_num_tokens, h->d_pred_num_tokens, 1 * sizeof(int32_t),
                      cudaMemcpyDeviceToHost, h->stream) != cudaSuccess) return -31;
  if (cudaMemcpyAsync(pred_foot_contacts, h->d_pred_foot_contacts, 64 * 4 * sizeof(float),
                      cudaMemcpyDeviceToHost, h->stream) != cudaSuccess) return -32;

  return (cudaStreamSynchronize(h->stream) == cudaSuccess) ? 0 : -40;
}

void h2wbc_planner_trt_destroy(void* handle) {
  delete static_cast<TrtHandle*>(handle);
}

}  // extern "C"
