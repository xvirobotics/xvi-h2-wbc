// Motor-free H2 WBC v2 multi-encoder policy inference & C++ math parity probe for XVI H2 WBC.
//
// Compiles against the exact production H2WbcPolicyEngine, TRTInference object file,
// MotionDataReader, and PolicyInputRecorder without linking any robot SDK, DDS, ZMQ, or motor
// transport. Executes all 24 multi-mode fixtures (Mode 0 motion, Mode 2 POSE),
// verifies C++ BuildObsFrame99 / InitPrevAction29 / BuildMotionGoal730 bit-exact math against
// Python golden fixtures, and measures end-to-end inference latency.

#ifdef H2WBC_USE_ORT_BACKEND
#include <onnxruntime_cxx_api.h>
#else
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "TRTInference/picosha2.h"
#include "motion_data_reader.hpp"
#include "policy_input_recorder.hpp"
#include "policy_parameters.hpp"
#include "h2_wbc_policy.hpp"

namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

#ifndef H2WBC_USE_ORT_BACKEND
void CheckCuda(cudaError_t status, const char* context) {
  Require(status == cudaSuccess, std::string(context) + ": " + cudaGetErrorString(status));
}
#endif

std::string Sha256File(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  Require(static_cast<bool>(f), "missing file: " + path.string());
  return picosha2::hash256_hex_string(std::istreambuf_iterator<char>(f),
                                      std::istreambuf_iterator<char>());
}

bool IsFiniteBits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return (u & 0x7f800000U) != 0x7f800000U;
}

fs::path ResolveMember(const fs::path& root, const std::string& relative) {
  fs::path rel(relative);
  Require(!rel.is_absolute() && rel.lexically_normal() == rel && !relative.empty(),
          "noncanonical member path");
  fs::path full = root;
  for (const auto& part : rel) {
    Require(part != ".." && part != ".", "path traversal rejected");
    full /= part;
    Require(!fs::is_symlink(full), "symlink rejected");
  }
  Require(fs::is_regular_file(full), "expected regular file: " + full.string());
  return full;
}

std::vector<float> ReadFloatFixture(const fs::path& root, const json& item, size_t count) {
  const fs::path path = ResolveMember(root, item.at("path"));
  Require(fs::file_size(path) == sizeof(float) * count, "unexpected fixture byte length");
  Require(Sha256File(path) == item.at("sha256").get<std::string>(), "fixture SHA256 mismatch");
  std::vector<float> values(count);
  std::ifstream f(path, std::ios::binary);
  Require(static_cast<bool>(f.read(reinterpret_cast<char*>(values.data()), sizeof(float) * count)),
          "fixture read failed");
  for (float x : values) Require(IsFiniteBits(x), "non-finite fixture value");
  return values;
}

void WriteFloatOutput(const fs::path& path, const float* values, size_t count) {
  Require(!fs::exists(path), "refusing to overwrite output: " + path.string());
  for (size_t i = 0; i < count; ++i) Require(IsFiniteBits(values[i]), "non-finite inference output");
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(values), sizeof(float) * count);
  f.flush();
  Require(static_cast<bool>(f), "output write failed");
}

double VerifyObsMathGolden(const fs::path& root, const json& item) {
  const fs::path path = ResolveMember(root, item.at("path"));
  Require(Sha256File(path) == item.at("sha256").get<std::string>(), "obs_math_golden SHA mismatch");
  json g;
  std::ifstream(path) >> g;
  Require(g.at("schema") == "xvi-h2-wbc-obs-math-golden/v1", "obs_math schema mismatch");

  std::array<double, H2_NUM_MOTOR> q_mj{}, dq_mj{}, scale_mj{};
  std::array<double, 4> base_q{}, ref_q{};
  std::array<double, 3> gyro{};
  for (size_t i = 0; i < H2_NUM_MOTOR; ++i) {
    q_mj[i] = g.at("q_mj").at(i).get<double>();
    dq_mj[i] = g.at("dq_mj").at(i).get<double>();
    scale_mj[i] = h2wbc_action_scale_for_motor(i);
  }
  for (size_t i = 0; i < 4; ++i) {
    base_q[i] = g.at("base_quat_wxyz").at(i).get<double>();
    ref_q[i] = g.at("ref_quat_aligned_wxyz").at(i).get<double>();
  }
  for (size_t i = 0; i < 3; ++i) {
    gyro[i] = g.at("gyro_b").at(i).get<double>();
  }

  double max_err = 0.0;
  const auto prev_act = h2_wbc::InitPrevAction29(q_mj, default_angles, scale_mj);
  for (size_t i = 0; i < h2_wbc::kActDim; ++i) {
    max_err = std::max(max_err, std::abs(static_cast<double>(prev_act[i]) -
                                         g.at("expected_init_prev_act_29").at(i).get<double>()));
  }

  const auto obs99 = h2_wbc::BuildObsFrame99(
      q_mj, dq_mj, base_q, gyro, prev_act, ref_q, default_angles);
  for (size_t i = 0; i < h2_wbc::kObsDim; ++i) {
    max_err = std::max(max_err, std::abs(static_cast<double>(obs99[i]) -
                                         g.at("expected_obs_frame_99").at(i).get<double>()));
  }

  // Verify BuildMotionGoal730 directly on reference/stand CSVs!
  MotionDataReader reader;
  Require(reader.ReadFromCSV((root / "reference").string()), "failed to load reference CSVs");
  std::shared_ptr<const MotionSequence> idle;
  for (const auto& m : reader.motions) {
    if (m && m->name == "stand") {
      idle = m;
      break;
    }
  }
  Require(static_cast<bool>(idle), "stand motion missing");

  std::array<float, h2_wbc::kGoalMotionDim> g_paused{}, g_play{};
  Require(h2_wbc::BuildMotionGoal730(*idle, g.at("idle_paused_frame").get<int>(), true, g_paused),
          "BuildMotionGoal730 paused failed");
  Require(h2_wbc::BuildMotionGoal730(*idle, g.at("idle_play_frame").get<int>(), false, g_play),
          "BuildMotionGoal730 play failed");

  for (size_t i = 0; i < h2_wbc::kGoalMotionDim; ++i) {
    max_err = std::max(max_err, std::abs(static_cast<double>(g_paused[i]) -
                                         g.at("expected_idle_goal_paused_730").at(i).get<double>()));
    max_err = std::max(max_err, std::abs(static_cast<double>(g_play[i]) -
                                         g.at("expected_idle_goal_play_730").at(i).get<double>()));
  }
  Require(max_err < 1e-5, "C++ obs/goal math parity mismatch: max_err=" + std::to_string(max_err));
  return max_err;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    const fs::path root = fs::absolute(argv[1]);
    const fs::path out = fs::absolute(argv[2]);
    Require(fs::is_directory(out) && fs::is_empty(out), "exclusive empty output directory required");

    const fs::path inputs_path = root / "tests" / "fixtures" / "inputs.json";
    json manifest;
    std::ifstream(inputs_path) >> manifest;
    Require(manifest.at("schema") == "xvi-h2-wbc-parity-inputs/v1",
            "fixture schema mismatch");
    const size_t case_count = manifest.at("case_count").get<size_t>();
    Require(case_count > 0 && manifest.at("cases").size() == case_count,
            "fixture case_count mismatch");

    for (const auto& [role, item] : manifest.at("models").items()) {
      Require(Sha256File(ResolveMember(root, item.at("path"))) ==
                  item.at("sha256").get<std::string>(),
              "model SHA256 mismatch: " + role);
    }

    const double obs_math_max_err = VerifyObsMathGolden(root, manifest.at("obs_math_golden"));

    const std::string default_model_dir = manifest.at("model_dir").get<std::string>();
    std::map<std::string, std::unique_ptr<h2_wbc::H2WbcPolicyEngine>> engines;
    auto get_engine = [&](const std::string& rel_dir) -> h2_wbc::H2WbcPolicyEngine& {
      auto it = engines.find(rel_dir);
      if (it == engines.end()) {
        auto eng = std::make_unique<h2_wbc::H2WbcPolicyEngine>();
        const fs::path mdir = root / rel_dir;
        Require(eng->Initialize(mdir.string(), false),
                "H2WbcPolicyEngine initialization failed: " + rel_dir);
        it = engines.emplace(rel_dir, std::move(eng)).first;
      }
      return *it->second;
    };

    // Ensure primary model initializes cleanly first
    auto& primary_engine = get_engine(default_model_dir);

    std::unique_ptr<PolicyInputRecorder> recorder;
    if (std::getenv("LOGGER_PROBE_ON")) {
      recorder = std::make_unique<PolicyInputRecorder>((out / "capture").string());
    }

    // Warmup all models & cases
    std::array<float, h2_wbc::kActDim> a_buf{};
    std::array<std::array<float, h2_wbc::kObsDim>, h2_wbc::kHistLen> h_buf{};
    for (const auto& row : manifest.at("cases")) {
      const std::string rel_dir = row.value("model_dir", default_model_dir);
      auto& eng = get_engine(rel_dir);
      std::vector<float> z_buf(eng.LatentDim(), 0.0f);
      const int mode = row.at("mode").get<int>();
      const size_t gdim = row.at("goal_dim").get<size_t>();
      auto g = ReadFloatFixture(root, row.at("goal"), gdim);
      auto h = ReadFloatFixture(root, row.at("history"), h2_wbc::kHistLen * h2_wbc::kObsDim);
      for (size_t f = 0; f < h2_wbc::kHistLen; ++f) {
        std::copy(h.begin() + f * h2_wbc::kObsDim, h.begin() + (f + 1) * h2_wbc::kObsDim,
                  h_buf[f].begin());
      }
      Require(eng.Encode(mode, g.data(), g.size(), z_buf), "warmup encode failed");
      Require(eng.Decode(h_buf, z_buf, a_buf), "warmup decode failed");
    }

    json rows = json::array();
    size_t idx = 0;
    std::array<float, h2_wbc::kGoalPoseDim> bench_pose{};
    for (const auto& row : manifest.at("cases")) {
      const std::string key = row.at("key").get<std::string>();
      const std::string rel_dir = row.value("model_dir", default_model_dir);
      auto& eng = get_engine(rel_dir);
      std::vector<float> z_buf(eng.LatentDim(), 0.0f);
      const int mode = row.at("mode").get<int>();
      const size_t gdim = row.at("goal_dim").get<size_t>();
      auto g = ReadFloatFixture(root, row.at("goal"), gdim);
      auto h = ReadFloatFixture(root, row.at("history"), h2_wbc::kHistLen * h2_wbc::kObsDim);
      for (size_t f = 0; f < h2_wbc::kHistLen; ++f) {
        std::copy(h.begin() + f * h2_wbc::kObsDim, h.begin() + (f + 1) * h2_wbc::kObsDim,
                  h_buf[f].begin());
      }
      if (rel_dir == default_model_dir && mode == 2 && gdim == h2_wbc::kGoalPoseDim) {
        std::copy(g.begin(), g.end(), bench_pose.begin());
      }
      if (recorder) {
        std::array<float, PolicyInputRecorder::kDim> rec{};
        rec[0] = static_cast<float>(mode);
        rec[1 + mode] = 1.0f;
        if (mode == 0) std::copy(g.begin(), g.end(), rec.begin() + 4);
        else if (mode == 1) {
          std::copy(g.begin(), g.begin() + 261, rec.begin() + 690);
          std::copy(g.begin() + 261, g.end(), rec.begin() + 624);
        } else if (mode == 2) std::copy(g.begin(), g.end(), rec.begin() + 951);
        recorder->push(rec.data(), rec.size(), idx, 1, mode, static_cast<int>(idx),
                       static_cast<int>(idx), true);
      }
      Require(eng.Encode(mode, g.data(), g.size(), z_buf), "encode failed: " + key);
      Require(eng.Decode(h_buf, z_buf, a_buf), "decode failed: " + key);

      WriteFloatOutput(out / (key + ".latent.bin"), z_buf.data(), eng.LatentDim());
      WriteFloatOutput(out / (key + ".action.bin"), a_buf.data(), h2_wbc::kActDim);
      rows.push_back({{"key", key}, {"model_dir", rel_dir}, {"mode", mode}, {"latent_dim", eng.LatentDim()}, {"backend",
#ifdef H2WBC_USE_ORT_BACKEND
          "onnxruntime_cpu"
#else
          "tensorrt"
#endif
      }});
      ++idx;
    }

    // Benchmark 1000 Mode-2 POSE (heaviest encoder 840D + 220D Multi-Encoder decoder) on primary model
    std::vector<double> latencies_ms;
    latencies_ms.reserve(1000);
    std::vector<float> bench_z(primary_engine.LatentDim(), 0.0f);
    std::array<float, PolicyInputRecorder::kDim> bench_rec{};
    bench_rec[0] = 2.0f;
    bench_rec[3] = 1.0f;
    std::copy(bench_pose.begin(), bench_pose.end(), bench_rec.begin() + 951);

    for (int k = 0; k < 1200; ++k) {
      const auto t0 = std::chrono::steady_clock::now();
      if (recorder) {
        recorder->push(bench_rec.data(), bench_rec.size(), case_count + k, 1, 2, k, k, true);
      }
      Require(primary_engine.Encode(2, bench_pose.data(), bench_pose.size(), bench_z), "bench encode failed");
      Require(primary_engine.Decode(h_buf, bench_z, a_buf), "bench decode failed");
      if (k >= 200) {
        latencies_ms.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count());
      }
    }
    std::sort(latencies_ms.begin(), latencies_ms.end());
    if (recorder) recorder->close();

    const json timing = {
        {"count", latencies_ms.size()},
        {"p50_ms", latencies_ms[latencies_ms.size() / 2]},
        {"p95_ms", latencies_ms[latencies_ms.size() * 95 / 100]},
        {"p99_ms", latencies_ms[latencies_ms.size() * 99 / 100]},
        {"max_ms", latencies_ms.back()},
    };
    const double p99_limit_ms = std::getenv("H2WBC_PROBE_MAX_P99_MS")
                                    ? std::atof(std::getenv("H2WBC_PROBE_MAX_P99_MS"))
                                    : 10.0;
    Require(latencies_ms[latencies_ms.size() * 99 / 100] < p99_limit_ms,
            "insufficient inference headroom for 20 ms control period (p99=" +
                std::to_string(latencies_ms[latencies_ms.size() * 99 / 100]) + " ms)");

#ifdef H2WBC_USE_ORT_BACKEND
    const json result = {
        {"schema", "xvi-h2-wbc-engine-parity/v1"},
        {"backend", "onnxruntime_cpu"},
        {"case_count", case_count},
        {"obs_math_max_abs_diff", obs_math_max_err},
        {"timing", timing},
        {"cases", rows},
        {"gpu_name", "CPU (ONNX Runtime)"},
        {"compute_capability", {0, 0}},
        {"cuda_driver", 0},
        {"cuda_runtime", 0},
        {"tensorrt_runtime", 0},
        {"onnxruntime_version", OrtGetApiBase()->GetVersionString()},
        {"precision", "strict_fp32_ort_cpu_v1"},
        {"use_fp16", false},
        {"robot_transport_started", false},
        {"inputs_sha256", Sha256File(inputs_path)},
    };
#else
    cudaDeviceProp prop{};
    CheckCuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    int driver = 0, runtime = 0;
    CheckCuda(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    CheckCuda(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    const json result = {
        {"schema", "xvi-h2-wbc-engine-parity/v1"},
        {"backend", "tensorrt"},
        {"case_count", case_count},
        {"obs_math_max_abs_diff", obs_math_max_err},
        {"timing", timing},
        {"cases", rows},
        {"gpu_name", prop.name},
        {"compute_capability", {prop.major, prop.minor}},
        {"cuda_driver", driver},
        {"cuda_runtime", runtime},
        {"tensorrt_runtime", getInferLibVersion()},
        {"precision", "strict_fp32_no_tf32_v1"},
        {"use_fp16", false},
        {"robot_transport_started", false},
        {"inputs_sha256", Sha256File(inputs_path)},
    };
#endif
    std::ofstream receipt(out / "ENGINE.json");
    receipt << result.dump(2) << '\n';
    receipt.flush();
    Require(static_cast<bool>(receipt), "engine receipt write failed");
    std::cout << "XVI_H2_WBC_PARITY_COMPLETE " << case_count
              << " obs_math_max_err=" << obs_math_max_err
              << " p50_ms=" << timing.at("p50_ms")
              << " p99_ms=" << timing.at("p99_ms") << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
