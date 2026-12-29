#ifndef H2_WBC_POLICY_HPP
#define H2_WBC_POLICY_HPP

#include <TRTInference/InferenceEngine.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef H2WBC_USE_ORT_BACKEND
#include <cuda_runtime.h>
#endif

#include "math_utils.hpp"
#include "motion_data_reader.hpp"
#include "policy_parameters.hpp"
#include "robot_parameters.hpp"

namespace h2_wbc {

constexpr size_t kObsDim = 99;
constexpr size_t kHistLen = 10;
constexpr size_t kActDim = 29;
constexpr size_t kDefaultLatentDim = 128;
constexpr size_t kMultiEncoderLatentDim = 220;
constexpr size_t kGoalMotionDim = 730;
constexpr size_t kGoalHybridDim = 267;
constexpr size_t kGoalPoseDim = 840;

inline bool AllFinite(const float* data, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) return false;
  }
  return true;
}

/// Yaw-only heading matrix from pelvis +x axis projected onto XY (matches H2 WBC `heading(R)`).
inline std::array<std::array<double, 3>, 3> HeadingMatrixFromR(
    const std::array<std::array<double, 3>, 3>& R) {
  const double x = R[0][0];
  const double y = R[1][0];
  const double n = std::sqrt(x * x + y * y + 1e-12);
  const double c = x / n;
  const double s = y / n;
  return {{{c, -s, 0.0}, {s, c, 0.0}, {0.0, 0.0, 1.0}}};
}

inline std::array<std::array<double, 3>, 3> Transpose3x3(
    const std::array<std::array<double, 3>, 3>& A) {
  return {{{A[0][0], A[1][0], A[2][0]},
           {A[0][1], A[1][1], A[2][1]},
           {A[0][2], A[1][2], A[2][2]}}};
}

inline std::array<std::array<double, 3>, 3> MatMul3x3(
    const std::array<std::array<double, 3>, 3>& A,
    const std::array<std::array<double, 3>, 3>& B) {
  std::array<std::array<double, 3>, 3> C{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    }
  }
  return C;
}

inline std::array<double, 3> MatVec3(
    const std::array<std::array<double, 3>, 3>& A,
    const std::array<double, 3>& v) {
  return {A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
          A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
          A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2]};
}

/// First two columns of 3x3 rotation matrix flattened row-wise: [R00, R01, R10, R11, R20, R21].
inline std::array<double, 6> MatTo6D(const std::array<std::array<double, 3>, 3>& R) {
  return {R[0][0], R[0][1], R[1][0], R[1][1], R[2][0], R[2][1]};
}

/// Initial previous action on CONTROL tick 0: (q0_mj[PIDX] - default[PIDX]) / scale[PIDX].
inline std::array<float, kActDim> InitPrevAction29(
    const std::array<double, H2_NUM_MOTOR>& q_mj,
    const std::array<double, H2_NUM_MOTOR>& default_q_mj,
    const std::array<double, H2_NUM_MOTOR>& scale_mj) {
  std::array<float, kActDim> prev{};
  for (size_t k = 0; k < kActDim; ++k) {
    const size_t m = static_cast<size_t>(H2_WBC_POLICY_IDX_IN_MUJOCO[k]);
    const double s = std::max(scale_mj[m], 1e-6);
    prev[k] = static_cast<float>((q_mj[m] - default_q_mj[m]) / s);
  }
  return prev;
}

/// Build exact 99D H2 WBC proprioceptive frame:
///   [0..29)   q_mj[PIDX] - default_q_mj[PIDX]
///   [29..58)  dq_mj[PIDX]
///   [58..61)  gyro_b (pelvis body frame)
///   [61..64)  -R_base[2, :] (projected gravity in body frame)
///   [64..93)  prev_act_29 (MuJoCo 29D order)
///   [93..99)  mat_to_6d(R_base^T @ R_ref_aligned)
inline std::array<float, kObsDim> BuildObsFrame99(
    const std::array<double, H2_NUM_MOTOR>& q_mj,
    const std::array<double, H2_NUM_MOTOR>& dq_mj,
    const std::array<double, 4>& base_quat_wxyz,
    const std::array<double, 3>& gyro_b,
    const std::array<float, kActDim>& prev_act_29,
    const std::array<double, 4>& ref_quat_aligned_wxyz,
    const std::array<double, H2_NUM_MOTOR>& default_q_mj) {
  std::array<float, kObsDim> out{};
  for (size_t k = 0; k < kActDim; ++k) {
    const size_t m = static_cast<size_t>(H2_WBC_POLICY_IDX_IN_MUJOCO[k]);
    out[k] = static_cast<float>(q_mj[m] - default_q_mj[m]);
    out[29 + k] = static_cast<float>(dq_mj[m]);
  }
  out[58] = static_cast<float>(gyro_b[0]);
  out[59] = static_cast<float>(gyro_b[1]);
  out[60] = static_cast<float>(gyro_b[2]);

  const auto R_base = quat_to_rotation_matrix_d(base_quat_wxyz);
  out[61] = static_cast<float>(-R_base[2][0]);
  out[62] = static_cast<float>(-R_base[2][1]);
  out[63] = static_cast<float>(-R_base[2][2]);

  for (size_t k = 0; k < kActDim; ++k) {
    out[64 + k] = prev_act_29[k];
  }

  const auto R_ref = quat_to_rotation_matrix_d(ref_quat_aligned_wxyz);
  const auto R_rel = MatMul3x3(Transpose3x3(R_base), R_ref);
  const auto ori6 = MatTo6D(R_rel);
  for (size_t i = 0; i < 6; ++i) {
    out[93 + i] = static_cast<float>(ori6[i]);
  }
  return out;
}

/// Build exact 730D Mode-0 motion goal (10 future frames f+1..f+10, or repeated f when paused):
///   Per frame (73D): [dp_heading(3), rot6_heading(6), v_body(3), w_body(3), q_mj_29(29), dq_mj_29*0.1(29)].
inline bool BuildMotionGoal730(
    const MotionSequence& motion,
    int current_frame,
    bool paused,
    std::array<float, kGoalMotionDim>& out) {
  if (motion.timesteps <= 0 || motion.GetNumJoints() < H2_NUM_MOTOR ||
      motion.GetNumBodies() < 1 || motion.GetNumBodyQuaternions() < 1) {
    return false;
  }
  const int f_cur = std::clamp(current_frame, 0, motion.timesteps - 1);
  const auto p_cur = motion.BodyPositions(f_cur)[0];
  const auto R_cur = quat_to_rotation_matrix_d(motion.BodyQuaternions(f_cur)[0]);
  const auto Ht = Transpose3x3(HeadingMatrixFromR(R_cur));

  for (int k = 0; k < 10; ++k) {
    const int tf = paused ? f_cur : std::min(f_cur + k + 1, motion.timesteps - 1);
    const auto p_f = motion.BodyPositions(tf)[0];
    const std::array<double, 3> dp_w = {p_f[0] - p_cur[0], p_f[1] - p_cur[1], p_f[2] - p_cur[2]};
    const auto dp_h = MatVec3(Ht, dp_w);

    const auto Rf = quat_to_rotation_matrix_d(motion.BodyQuaternions(tf)[0]);
    const auto rot6 = MatTo6D(MatMul3x3(Ht, Rf));

    std::array<double, 3> v_loc = {0.0, 0.0, 0.0};
    std::array<double, 3> w_loc = {0.0, 0.0, 0.0};
    if (!paused) {
      const auto Rf_t = Transpose3x3(Rf);
      v_loc = MatVec3(Rf_t, motion.BodyLinVelocities(tf)[0]);
      w_loc = MatVec3(Rf_t, motion.BodyAngVelocities(tf)[0]);
    }

    const double* q_il = motion.JointPositions(tf);
    const double* dq_il = motion.JointVelocities(tf);

    const size_t base = static_cast<size_t>(k) * 73;
    out[base + 0] = static_cast<float>(dp_h[0]);
    out[base + 1] = static_cast<float>(dp_h[1]);
    out[base + 2] = static_cast<float>(dp_h[2]);
    for (int i = 0; i < 6; ++i) out[base + 3 + i] = static_cast<float>(rot6[i]);
    out[base + 9] = static_cast<float>(v_loc[0]);
    out[base + 10] = static_cast<float>(v_loc[1]);
    out[base + 11] = static_cast<float>(v_loc[2]);
    out[base + 12] = static_cast<float>(w_loc[0]);
    out[base + 13] = static_cast<float>(w_loc[1]);
    out[base + 14] = static_cast<float>(w_loc[2]);
    for (size_t j = 0; j < kActDim; ++j) {
      const size_t mj_idx = static_cast<size_t>(H2_WBC_POLICY_IDX_IN_MUJOCO[j]);
      const size_t il_idx = static_cast<size_t>(isaaclab_to_mujoco[mj_idx]);
      out[base + 15 + j] = static_cast<float>(q_il[il_idx]);
      out[base + 44 + j] = paused ? 0.0f : static_cast<float>(dq_il[il_idx] * 0.1);
    }
  }
  return AllFinite(out.data(), out.size());
}

/// Wrapper around one TRT/ORT encoder ONNX model (single float32 input -> latent_dim latent).
class SingleGoalEncoder {
 public:
  SingleGoalEncoder() = default;
  ~SingleGoalEncoder() { Destroy(); }

  bool Initialize(const std::string& onnx_path,
                  const std::string& expected_input_name,
                  size_t expected_input_dim,
                  size_t expected_latent_dim,
                  const std::string& cache_prefix,
                  bool use_fp16 = false) {
    try {
      engine_ = std::make_unique<TRTInferenceEngine>();
      Options opts;
      opts.deviceID = 0;
      std::string prefix = cache_prefix;
      if (use_fp16) {
        opts.precision = Precision::FP16;
        prefix += "fp16_";
      }
      std::string trt_file;
      if (!ConvertONNXToTRT(opts, onnx_path, trt_file, prefix, false)) {
        std::cerr << "✗ H2 WBC encoder convert failed: " << onnx_path << std::endl;
        return false;
      }
      if (!engine_->Initialize(trt_file, opts.deviceID, opts.dynamic_axes_names) ||
          !engine_->InitInputs({})) {
        std::cerr << "✗ H2 WBC encoder init failed: " << trt_file << std::endl;
        return false;
      }
      auto in_names = engine_->GetInputTensorNames();
      auto out_names = engine_->GetOutputTensorNames();
      if (in_names.size() != 1 || in_names[0] != expected_input_name ||
          out_names.size() != 1 || out_names[0] != "latent") {
        std::cerr << "✗ H2 WBC encoder I/O mismatch for " << onnx_path << std::endl;
        return false;
      }
      std::vector<int64_t> in_dims, out_dims;
      if (!engine_->GetTensorShape(expected_input_name, in_dims) ||
          !engine_->GetTensorShape("latent", out_dims)) {
        return false;
      }
      const size_t in_dim = std::accumulate(in_dims.begin(), in_dims.end(), size_t{1}, std::multiplies<size_t>());
      const size_t out_dim = std::accumulate(out_dims.begin(), out_dims.end(), size_t{1}, std::multiplies<size_t>());
      if (in_dim != expected_input_dim || out_dim != expected_latent_dim) {
        std::cerr << "✗ H2 WBC encoder shape mismatch: in=" << in_dim
                  << " (expected " << expected_input_dim << "), out=" << out_dim
                  << " (expected " << expected_latent_dim << ")" << std::endl;
        return false;
      }
      input_name_ = expected_input_name;
      input_dim_ = in_dim;
      latent_dim_ = out_dim;
      input_buf_.assign(in_dim, 0.0f);
      latent_buf_.assign(out_dim, 0.0f);
      engine_->SetInputData(input_name_, input_buf_.data(), input_buf_.size());
#ifndef H2WBC_USE_ORT_BACKEND
      if (cudaStreamCreate(&stream_) != cudaSuccess) return false;
#endif
      initialized_ = true;
      return true;
    } catch (const std::exception& e) {
      std::cerr << "✗ H2 WBC SingleGoalEncoder exception: " << e.what() << std::endl;
      return false;
    }
  }

  bool Encode(const float* goal, size_t dim, std::vector<float>& latent_out) {
    if (!initialized_ || dim != input_dim_ || latent_out.size() != latent_dim_ ||
        !AllFinite(goal, dim)) {
      return false;
    }
    std::copy(goal, goal + dim, input_buf_.begin());
    engine_->SetInputData(input_name_, input_buf_.data(), input_buf_.size());
    if (!engine_->Enqueue(stream_)) return false;
    engine_->GetOutputDataAsync("latent", latent_buf_.data(), latent_buf_.size(), stream_);
#ifndef H2WBC_USE_ORT_BACKEND
    cudaStreamSynchronize(stream_);
#endif
    if (!AllFinite(latent_buf_.data(), latent_dim_)) return false;
    std::copy(latent_buf_.begin(), latent_buf_.end(), latent_out.begin());
    return true;
  }

  void Destroy() {
    if (engine_) {
      engine_->Destroy();
      engine_.reset();
    }
#ifndef H2WBC_USE_ORT_BACKEND
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
#endif
    initialized_ = false;
    latent_dim_ = 0;
  }

 private:
  std::unique_ptr<TRTInferenceEngine> engine_;
  std::string input_name_;
  size_t input_dim_ = 0;
  size_t latent_dim_ = 0;
  std::vector<float> input_buf_;
  std::vector<float> latent_buf_;
  cudaStream_t stream_ = nullptr;
  bool initialized_ = false;
};

/// Multi-encoder + shared decoder engine for Unitree H2 WBC (supports 128D & 220D latents).
/// Works identically on x86_64 CPU ONNX Runtime (H2 PC2) and aarch64 TensorRT (Thor).
class H2WbcPolicyEngine {
 public:
  H2WbcPolicyEngine() = default;
  ~H2WbcPolicyEngine() { Destroy(); }

  bool Initialize(const std::string& model_dir, bool use_fp16 = false) {
    namespace fs = std::filesystem;
    const fs::path dir(model_dir);

    // 1. Initialize shared decoder first to auto-detect latent_dim (128D or 220D Multi-Encoder)
    try {
      decoder_ = std::make_unique<TRTInferenceEngine>();
      Options opts;
      opts.deviceID = 0;
      std::string prefix = "wbc_decoder_";
      if (use_fp16) {
        opts.precision = Precision::FP16;
        prefix += "fp16_";
      }
      std::string trt_file;
      const std::string dec_path = (dir / "decoder.onnx").string();
      if (!ConvertONNXToTRT(opts, dec_path, trt_file, prefix, false) ||
          !decoder_->Initialize(trt_file, opts.deviceID, opts.dynamic_axes_names) ||
          !decoder_->InitInputs({})) {
        std::cerr << "✗ H2 WBC decoder init failed: " << dec_path << std::endl;
        return false;
      }
      auto in_names = decoder_->GetInputTensorNames();
      auto out_names = decoder_->GetOutputTensorNames();
      if (in_names.size() != 2 ||
          std::find(in_names.begin(), in_names.end(), "history") == in_names.end() ||
          std::find(in_names.begin(), in_names.end(), "latent") == in_names.end() ||
          out_names.size() != 1 || out_names[0] != "action") {
        std::cerr << "✗ H2 WBC decoder I/O names mismatch" << std::endl;
        return false;
      }
      std::vector<int64_t> h_dims, z_dims, a_dims;
      if (!decoder_->GetTensorShape("history", h_dims) ||
          !decoder_->GetTensorShape("latent", z_dims) ||
          !decoder_->GetTensorShape("action", a_dims)) {
        return false;
      }
      const size_t h_sz = std::accumulate(h_dims.begin(), h_dims.end(), size_t{1}, std::multiplies<size_t>());
      const size_t z_sz = std::accumulate(z_dims.begin(), z_dims.end(), size_t{1}, std::multiplies<size_t>());
      const size_t a_sz = std::accumulate(a_dims.begin(), a_dims.end(), size_t{1}, std::multiplies<size_t>());
      const bool valid_z = (z_sz == kDefaultLatentDim || z_sz == kMultiEncoderLatentDim);
      if (h_sz != kHistLen * kObsDim || !valid_z || a_sz != kActDim) {
        std::cerr << "✗ H2 WBC decoder shape mismatch: h=" << h_sz
                  << " z=" << z_sz << " a=" << a_sz << std::endl;
        return false;
      }
      latent_dim_ = z_sz;
      hist_buf_.assign(kHistLen * kObsDim, 0.0f);
      latent_buf_.assign(latent_dim_, 0.0f);
      act_buf_.assign(kActDim, 0.0f);
      decoder_->SetInputData("history", hist_buf_.data(), hist_buf_.size());
      decoder_->SetInputData("latent", latent_buf_.data(), latent_buf_.size());
#ifndef H2WBC_USE_ORT_BACKEND
      if (cudaStreamCreate(&dec_stream_) != cudaSuccess) return false;
#endif
    } catch (const std::exception& e) {
      std::cerr << "✗ H2WbcPolicyEngine decoder exception: " << e.what() << std::endl;
      return false;
    }

    // 2. Initialize required Mode-0 (Planner/Motion) and Mode-2 (PICO POSE) encoders
    if (!enc_motion_.Initialize((dir / "encoder_motion.onnx").string(), "goal_motion", kGoalMotionDim, latent_dim_, "wbc_enc_motion_", use_fp16)) {
      return false;
    }
    if (!enc_pose_.Initialize((dir / "encoder_pose.onnx").string(), "goal_pose", kGoalPoseDim, latent_dim_, "wbc_enc_pose_", use_fp16)) {
      return false;
    }

    // 3. Optional Mode-1 (Hybrid VR3PT): only loaded for legacy 128D bundles that ship encoder_hybrid.onnx
    has_hybrid_ = false;
    const fs::path hyb_path = dir / "encoder_hybrid.onnx";
    if (latent_dim_ == kDefaultLatentDim && fs::is_regular_file(hyb_path)) {
      if (!enc_hybrid_.Initialize(hyb_path.string(), "goal_hybrid", kGoalHybridDim, latent_dim_, "wbc_enc_hybrid_", use_fp16)) {
        return false;
      }
      has_hybrid_ = true;
    }

    initialized_ = true;
    std::cout << "✓ H2 WBC multi-encoder policy loaded from: " << model_dir
              << " (modes 0:730D, 2:840D" << (has_hybrid_ ? ", 1:267D" : ", hybrid=disabled")
              << " -> z:" << latent_dim_ << "D + hist:" << kHistLen << "x" << kObsDim
              << "D -> act:" << kActDim << "D)" << std::endl;
    return true;
  }

  size_t LatentDim() const { return latent_dim_; }
  bool HasHybridEncoder() const { return has_hybrid_; }

  bool Encode(int mode, const float* goal, size_t dim, std::vector<float>& latent_out) {
    if (!initialized_) return false;
    if (mode == 0) return enc_motion_.Encode(goal, dim, latent_out);
    if (mode == 1) {
      if (!has_hybrid_) {
        std::cerr << "✗ H2WbcPolicyEngine::Encode Mode-1 hybrid encoder not enabled" << std::endl;
        return false;
      }
      return enc_hybrid_.Encode(goal, dim, latent_out);
    }
    if (mode == 2) return enc_pose_.Encode(goal, dim, latent_out);
    std::cerr << "✗ H2WbcPolicyEngine::Encode unsupported mode=" << mode << std::endl;
    return false;
  }

  bool Decode(const std::array<std::array<float, kObsDim>, kHistLen>& history,
              const std::vector<float>& latent,
              std::array<float, kActDim>& action_out) {
    if (!initialized_ || latent.size() != latent_dim_) return false;
    for (size_t f = 0; f < kHistLen; ++f) {
      std::copy(history[f].begin(), history[f].end(), hist_buf_.begin() + f * kObsDim);
    }
    if (!AllFinite(hist_buf_.data(), hist_buf_.size()) ||
        !AllFinite(latent.data(), latent_dim_)) {
      return false;
    }
    std::copy(latent.begin(), latent.end(), latent_buf_.begin());
    decoder_->SetInputData("history", hist_buf_.data(), hist_buf_.size());
    decoder_->SetInputData("latent", latent_buf_.data(), latent_buf_.size());
    if (!decoder_->Enqueue(dec_stream_)) return false;
    decoder_->GetOutputDataAsync("action", act_buf_.data(), act_buf_.size(), dec_stream_);
#ifndef H2WBC_USE_ORT_BACKEND
    cudaStreamSynchronize(dec_stream_);
#endif
    if (!AllFinite(act_buf_.data(), kActDim)) return false;
    std::copy(act_buf_.begin(), act_buf_.end(), action_out.begin());
    return true;
  }

  bool IsInitialized() const { return initialized_; }

  void Destroy() {
    enc_motion_.Destroy();
    enc_hybrid_.Destroy();
    enc_pose_.Destroy();
    if (decoder_) {
      decoder_->Destroy();
      decoder_.reset();
    }
#ifndef H2WBC_USE_ORT_BACKEND
    if (dec_stream_ != nullptr) {
      cudaStreamDestroy(dec_stream_);
      dec_stream_ = nullptr;
    }
#endif
    initialized_ = false;
    has_hybrid_ = false;
    latent_dim_ = 0;
  }

 private:
  SingleGoalEncoder enc_motion_;
  SingleGoalEncoder enc_hybrid_;
  SingleGoalEncoder enc_pose_;
  std::unique_ptr<TRTInferenceEngine> decoder_;
  std::vector<float> hist_buf_;
  std::vector<float> latent_buf_;
  std::vector<float> act_buf_;
  cudaStream_t dec_stream_ = nullptr;
  size_t latent_dim_ = 0;
  bool has_hybrid_ = false;
  bool initialized_ = false;
};

}  // namespace h2_wbc

#endif  // H2_WBC_POLICY_HPP
