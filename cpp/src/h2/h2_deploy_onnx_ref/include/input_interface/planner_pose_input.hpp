// Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
#pragma once
// Epoch-isolated Planner / Hybrid VR3PT / POSE / Gamepad Replay-Planner input interface for H2.
//
// In default mode (enable_gamepad_replay = false, `--input-type planner_pose`):
//   Receives external lower-body planner references (encoder mode 0), optional
//   in-place Hybrid VR3PT upper-body targets (encoder mode 1), and SMPL full-body
//   POSE references (encoder mode 2) over ZMQ while keeping PD gains and safety
//   stops unchanged.
//
// In unified gamepad replay+planner mode (enable_gamepad_replay = true,
// `--input-type replay_planner`):
//   Starts in local reference motion REPLAY after Unitree Start, and uses Unitree
//   X / F1 (or terminal M) to switch cleanly between local REPLAY and GPU
//   locomotion PLANNER (mode 0) with settle-before-exit back to REPLAY (mode 3)
//   and live IMU heading recapture. Hardware Select / terminal O / Ctrl-C always
//   trigger immediate damping shutdown directly in C++.

#include "zmq_endpoint_interface.hpp"

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

class PlannerPoseInput : public InputInterface {
 public:
  PlannerPoseInput(const std::string& host, int port, int feedback_port = 15587,
                   bool enable_gamepad_replay = false)
      : pose_(host, port, "pose", false, false),
        enable_gamepad_replay_(enable_gamepad_replay) {
    type_ = InputType::NETWORK;
    pose_.SetStreamEpoch(0, 0);
    if (const char* v = std::getenv("H2WBC_DISABLE_HYBRID_VR3PT");
        v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0)) {
      hybrid_disabled_ = true;
    }

    command_ = std::make_unique<ZMQPackedMessageSubscriber>(
        host, port, "command", 100, false, false, 3);
    command_->SetOnDecodedMessage([this](const auto&, const auto& hdr, const auto& bufs) {
      int64_t epoch = -1;
      int32_t mode = -1;
      bool stop = false;
      bool paused = false;
      if (hdr.NeedsByteSwap() || hdr.fields.size() != bufs.size()) return;
      for (size_t i = 0; i < bufs.size(); ++i) {
        const auto& f = hdr.fields[i];
        const auto& b = bufs[i];
        if (f.name == "stop" && f.dtype == "u8" && b.size == 1) {
          stop = *static_cast<const uint8_t*>(b.data) != 0;
        } else if (f.name == "stream_pause" && f.dtype == "u8" && b.size == 1) {
          paused = *static_cast<const uint8_t*>(b.data) != 0;
        } else if (f.name == "stream_epoch" && f.dtype == "i64" && b.size == 8) {
          std::memcpy(&epoch, b.data, 8);
        } else if (f.name == "stream_mode" && f.dtype == "i32" && b.size == 4) {
          std::memcpy(&mode, b.data, 4);
        }
      }
      if (stop) stop_latched_.store(true);
      const bool valid_mode =
          (mode == 0 || mode == 2) || (enable_gamepad_replay_ && mode == 3);
      if (epoch <= 0 || !valid_mode) return;
      std::lock_guard<std::mutex> lock(command_mutex_);
      // Reject stale epochs so an old message cannot roll back the active stream.
      if (epoch >= pending_epoch_) {
        pending_epoch_ = epoch;
        pending_mode_ = mode;
        pending_pause_ = paused;
        command_stamp_ = std::chrono::steady_clock::now();
      }
    });
    command_->Start();

    vr3pt_ = std::make_unique<ZMQPackedMessageSubscriber>(
        host, port, "vr3pt", 50, false, false, 3);
    vr3pt_->SetOnDecodedMessage([this](const auto&, const auto& hdr, const auto& bufs) {
      int64_t epoch = -1;
      uint8_t active = 0;
      bool has_pos = false;
      bool has_orn = false;
      std::array<double, 9> pos{};
      std::array<double, 12> orn{};
      if (hdr.NeedsByteSwap() || hdr.fields.size() != bufs.size()) return;
      for (size_t i = 0; i < bufs.size(); ++i) {
        const auto& f = hdr.fields[i];
        const auto& b = bufs[i];
        if (f.name == "stream_epoch" && f.dtype == "i64" && b.size == 8) {
          std::memcpy(&epoch, b.data, 8);
        } else if (f.name == "vr_active" && f.dtype == "u8" && b.size == 1) {
          active = *static_cast<const uint8_t*>(b.data);
        } else if (f.name == "vr_position" && f.dtype == "f32" && b.size == 9 * sizeof(float)) {
          const float* src = static_cast<const float*>(b.data);
          bool ok = true;
          for (int k = 0; k < 9; ++k) {
            if (!std::isfinite(src[k])) {
              ok = false;
              break;
            }
            pos[k] = static_cast<double>(src[k]);
          }
          has_pos = ok;
        } else if (f.name == "vr_orientation" && f.dtype == "f32" &&
                   b.size == 12 * sizeof(float)) {
          const float* src = static_cast<const float*>(b.data);
          bool ok = true;
          for (int k = 0; k < 12; ++k) {
            if (!std::isfinite(src[k])) {
              ok = false;
              break;
            }
            orn[k] = static_cast<double>(src[k]);
          }
          if (ok) {
            for (int q = 0; q < 3; ++q) {
              double n = std::sqrt(orn[q * 4 + 0] * orn[q * 4 + 0] +
                                   orn[q * 4 + 1] * orn[q * 4 + 1] +
                                   orn[q * 4 + 2] * orn[q * 4 + 2] +
                                   orn[q * 4 + 3] * orn[q * 4 + 3]);
              if (n < 1e-3) {
                ok = false;
                break;
              }
              for (int j = 0; j < 4; ++j) orn[q * 4 + j] /= n;
            }
          }
          has_orn = ok;
        }
      }
      if (epoch <= 0) return;
      if (hybrid_disabled_) {
        if (active != 0 && !hybrid_ignored_logged_.exchange(true)) {
          std::cout << "[PlannerPose] Hybrid VR3PT disabled in this release; ignoring left-stick toggle (staying in PLANNER)"
                    << std::endl;
        }
        return;
      }
      std::lock_guard<std::mutex> lock(vr3_mutex_);
      if (active != 0 && has_pos && has_orn) {
        vr3_epoch_ = epoch;
        vr3_pos_ = pos;
        vr3_orn_ = orn;
        vr3_active_ = true;
        vr3_stamp_ = std::chrono::steady_clock::now();
      } else if (active == 0) {
        vr3_active_ = false;
      }
    });
    vr3pt_->Start();

    feedback_fd_ = ::socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (feedback_fd_ < 0) throw std::runtime_error("PlannerPose feedback socket creation failed");
    feedback_address_.sin_family = AF_INET;
    feedback_address_.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    feedback_address_.sin_port = htons(feedback_port);
    if (enable_gamepad_replay_) {
      std::cout << "[ReplayPlanner] After Init Done: Start (or ']') enables standing policy.\n"
                << "  REPLAY:  A=Play  B=Reset  L1/R1=Prev/Next clip  D-pad L/R=Heading  Y=Re-align  X/F1=PLANNER\n"
                << "  PLANNER: L-Stick=Walk/Strafe  R-Stick=Turn  B=Stand/Settle  L1/R1=Pre-select clip  X/F1=REPLAY\n"
                << "  STOP:    Select (gamepad) / terminal 'O' / Ctrl-C -> immediate damping exit"
                << std::endl;
    } else {
      std::cout << "[PlannerPose] After Init Done: ABXY starts PLANNER; AX toggles POSE; "
                << "ABXY / O / Select triggers damping exit"
                << std::endl;
    }
  }

  ~PlannerPoseInput() override {
    if (vr3pt_) vr3pt_->Stop();
    command_->Stop();
    if (feedback_fd_ >= 0) ::close(feedback_fd_);
  }

  void UpdateGamepadRemoteData(const uint8_t* data, size_t count, bool ready) {
    ready_ = ready;
    if (!data || count != 40) return;
    uint16_t keys = 0;
    std::memcpy(&keys, data + 2, 2);
    // Ignore a held Start at initialization. Select is level-sensitive.
    if (pad_seen_ && ready && (keys & 4) && !(last_keys_ & 4)) start_latched_ = true;
    if (keys & 8) stop_latched_.store(true);
    if (enable_gamepad_replay_) {
      float lx = 0.0f, rx = 0.0f, ry = 0.0f, l2 = 0.0f, ly = 0.0f;
      std::memcpy(&lx, data + 4, 4);
      std::memcpy(&rx, data + 8, 4);
      std::memcpy(&ry, data + 12, 4);
      std::memcpy(&l2, data + 16, 4);
      std::memcpy(&ly, data + 20, 4);
      pad_lx_ = std::isfinite(lx) ? std::clamp(lx, -1.0f, 1.0f) : 0.0f;
      pad_ly_ = std::isfinite(ly) ? std::clamp(ly, -1.0f, 1.0f) : 0.0f;
      pad_rx_ = std::isfinite(rx) ? std::clamp(rx, -1.0f, 1.0f) : 0.0f;
      pad_ry_ = std::isfinite(ry) ? std::clamp(ry, -1.0f, 1.0f) : 0.0f;
      if (pad_seen_) {
        const uint16_t rising = static_cast<uint16_t>(keys & ~last_keys_);
        if (rising != 0) {
          const auto now = std::chrono::steady_clock::now();
          constexpr auto kDebounce = std::chrono::milliseconds(160);
          for (int bit = 0; bit < 16; ++bit) {
            if (bit == 2 || bit == 3) continue;  // Start / Select handled above
            const uint16_t mask = static_cast<uint16_t>(1u << bit);
            if (!(rising & mask)) continue;
            if (!pad_btn_fired_[bit] || (now - pad_btn_last_fire_[bit]) >= kDebounce) {
              pad_btn_fired_[bit] = true;
              pad_btn_last_fire_[bit] = now;
              pending_pad_edges_ = static_cast<uint16_t>(pending_pad_edges_ | mask);
            }
          }
        }
      }
      pad_keys_ = keys;
    }
    last_keys_ = keys;
    pad_seen_ = true;
  }

  void update() override {
    char ch;
    while (ReadStdinChar(ch)) {
      if (ch == 'o' || ch == 'O') {
        stop_latched_.store(true);
      } else if ((ch == 's' || ch == 'S' || ch == ']') && ready_) {
        start_latched_ = true;
      } else if (ch == 'f' || ch == 'F' || ch == 'h' || ch == 'H') {
        temperature_ = true;
      } else if (enable_gamepad_replay_) {
        if (ch == 't' || ch == 'T') pending_pad_edges_ |= static_cast<uint16_t>(1u << 8);        // A
        else if (ch == 'r' || ch == 'R') pending_pad_edges_ |= static_cast<uint16_t>(1u << 9);   // B
        else if (ch == 'm' || ch == 'M') pending_pad_edges_ |= static_cast<uint16_t>(1u << 10);  // X
        else if (ch == 'i' || ch == 'I') pending_pad_edges_ |= static_cast<uint16_t>(1u << 11);  // Y
        else if (ch == 'n' || ch == 'N') pending_pad_edges_ |= static_cast<uint16_t>(1u << 0);   // R1
        else if (ch == 'p' || ch == 'P') pending_pad_edges_ |= static_cast<uint16_t>(1u << 1);   // L1
        else if (ch == 'q' || ch == 'Q') pending_pad_edges_ |= static_cast<uint16_t>(1u << 15);  // D-left
        else if (ch == 'e' || ch == 'E') pending_pad_edges_ |= static_cast<uint16_t>(1u << 13);  // D-right
      }
    }
    // Endpoint shortcuts cannot change encoder mode or restart the stream.
  }

  void handle_input(MotionDataReader& reader, std::shared_ptr<const MotionSequence>& motion,
                    int& frame, OperatorState& op, bool& reinit, DataBuffer<HeadingState>& heading,
                    bool has_planner, PlannerState& planner,
                    DataBuffer<MovementState>& movement, std::mutex& motion_mutex,
                    bool& temperature) override {
    if (enable_gamepad_replay_) {
      HandleGamepadReplayInput(reader, motion, frame, op, reinit, heading, has_planner, planner,
                               movement, motion_mutex, temperature);
      return;
    }

    if (temperature_) {
      temperature = true;
      temperature_ = false;
    }
    if (stop_latched_.load()) {
      op.stop = true;
      SendFeedback(op, frame, motion, motion_mutex, true);
      return;
    }
    if (start_latched_) {
      start_latched_ = false;
      if (ready_ && !armed_) {
        armed_ = true;
        op.start = true;
        op.play = false;
        std::cout << "[PlannerPose] STANDING: waiting for ABXY calibration to enter PLANNER" << std::endl;
      }
    }

    int64_t wanted = 0;
    int mode = -1;
    bool paused = false;
    std::chrono::steady_clock::time_point command_stamp;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      wanted = pending_epoch_;
      mode = pending_mode_;
      paused = pending_pause_;
      command_stamp = command_stamp_;
    }

    if (wanted > epoch_) {
      if (!armed_ && !ready_) {
        op.stop = true;
        std::cerr << "[PlannerPose] ABXY before Init Done: stopped; restart after initialization"
                  << std::endl;
        SendFeedback(op, frame, motion, motion_mutex, true);
        return;
      }
      // Same network-start semantics as upstream ZMQManager, after initialization.
      if (!armed_) {
        armed_ = true;
        op.start = true;
        op.play = false;
      }
      epoch_ = wanted;
      mode_ = mode;
      active_epoch_.store(epoch_);
      active_mode_.store(mode_);
      {
        std::lock_guard<std::mutex> vlock(vr3_mutex_);
        vr3_active_ = false;
      }
      last_vr3_logged_ = false;
      pose_.SetStreamEpoch(epoch_, mode_ == 0 ? 1 : 3);
      {
        std::lock_guard<std::mutex> lock(motion_mutex);
        op.play = false;
        reinit = true;
      }
      switch_time_ = std::chrono::steady_clock::now();
      std::cout << "[PlannerPose] stream epoch=" << epoch_ << " encoder=" << mode_ << std::endl;
    }

    if (epoch_ > 0 && wanted == epoch_ && mode_ == 2 && paused) {
      // Intentional POSE pause holds the current reference; only fresh headset
      // heartbeat can keep it alive. Resume uses a new epoch and cleared buffer.
      op.play = false;
      if (std::chrono::steady_clock::now() - command_stamp > std::chrono::milliseconds(1500)) {
        op.stop = true;
        std::cerr << "[PlannerPose] paused input timeout" << std::endl;
      }
      SendFeedback(op, frame, motion, motion_mutex);
      return;
    }

    if (epoch_ > 0) {
      pose_.handle_input(reader, motion, frame, op, reinit, heading, false, planner, movement,
                         motion_mutex, temperature);
      // In-place Hybrid VR3PT (encoder 1) <-> Planner (encoder 0) switching
      // without resetting the lower-body motion buffer.
      if (mode_ == 0 && pose_.use_zmq_stream) {
        const bool vr3_now = HasVR3PointControl();
        if (vr3_now != last_vr3_logged_) {
          last_vr3_logged_ = vr3_now;
          std::cout << "[PlannerPose] Hybrid VR3PT "
                    << (vr3_now ? "ENABLED (encoder=1 teleop)" : "DISABLED (encoder=0 planner)")
                    << " epoch=" << epoch_ << std::endl;
        }
        std::lock_guard<std::mutex> lock(motion_mutex);
        if (motion && (motion->GetEncodeMode() == 0 || motion->GetEncodeMode() == 1)) {
          motion->SetEncodeMode(vr3_now ? 1 : 0);
        }
      }
      // Causal 10-frame SMPL window: newest received frame sits at slot 9.
      // Planner (mode 0) retains its future-reference playback cursor.
      if (mode_ == 2 && pose_.use_zmq_stream) {
        std::lock_guard<std::mutex> lock(motion_mutex);
        if (motion && motion->GetEncodeMode() == 2 && motion->timesteps >= 10) {
          frame = motion->timesteps - 10;
        } else {
          op.play = false;  // wait for one complete post-reset human window
        }
      }
      // A malformed packet must not silently fall back to a loaded motion.
      if (!pose_.use_zmq_stream) op.stop = true;
      auto now_stream = std::chrono::steady_clock::now();
      if (now_stream - command_stamp > std::chrono::milliseconds(1500)) {
        op.stop = true;
        std::cerr << "[PlannerPose] command heartbeat timeout" << std::endl;
      }
      auto stamp = pose_.GetLastUpdateTime();
      auto origin = stamp ? *stamp : switch_time_;
      // 2200ms gives bridge.py's 1500ms PICO-stale safe-hold (paused=true) priority over passive damping.
      if (now_stream - origin > std::chrono::milliseconds(2200)) {
        op.stop = true;
        std::cerr << "[PlannerPose] reference stream timeout" << std::endl;
      }
    }
    SendFeedback(op, frame, motion, motion_mutex);
  }

  bool HasHandJoints() const override { return pose_.HasHandJoints(); }
  std::pair<bool, std::array<double, 7>> GetHandPose(bool left) const override {
    return pose_.GetHandPose(left);
  }

  bool HasVR3PointControl() const override {
    if (hybrid_disabled_ || enable_gamepad_replay_) return false;
    if (active_mode_.load() != 0 || active_epoch_.load() <= 0) return false;
    std::lock_guard<std::mutex> lock(vr3_mutex_);
    if (!vr3_active_ || vr3_epoch_ != active_epoch_.load()) return false;
    return (std::chrono::steady_clock::now() - vr3_stamp_) < std::chrono::milliseconds(1500);
  }

  std::pair<bool, std::array<double, 9>> GetVR3PointPosition() const override {
    if (active_mode_.load() != 0 || active_epoch_.load() <= 0) {
      return InputInterface::GetVR3PointPosition();
    }
    std::lock_guard<std::mutex> lock(vr3_mutex_);
    if (!vr3_active_ || vr3_epoch_ != active_epoch_.load() ||
        (std::chrono::steady_clock::now() - vr3_stamp_) >= std::chrono::milliseconds(1500)) {
      return InputInterface::GetVR3PointPosition();
    }
    return {true, vr3_pos_};
  }

  std::pair<bool, std::array<double, 12>> GetVR3PointOrientation() const override {
    if (active_mode_.load() != 0 || active_epoch_.load() <= 0) {
      return InputInterface::GetVR3PointOrientation();
    }
    std::lock_guard<std::mutex> lock(vr3_mutex_);
    if (!vr3_active_ || vr3_epoch_ != active_epoch_.load() ||
        (std::chrono::steady_clock::now() - vr3_stamp_) >= std::chrono::milliseconds(1500)) {
      return InputInterface::GetVR3PointOrientation();
    }
    return {true, vr3_orn_};
  }

  bool HasExternalTokenState() const override { return false; }

  std::optional<std::chrono::steady_clock::time_point> GetLastUpdateTime() const override {
    return (epoch_ > 0 && mode_ != 3) ? pose_.GetLastUpdateTime() : std::nullopt;
  }

  // Read-only accessors called on the control thread after handle_input().
  int64_t CaptureEpoch() const { return epoch_; }
  int32_t CaptureCursor(int frame) const {
    return pose_.stream_window_start_ + std::max(0, frame - 5);
  }

 private:
  void CycleReplayMotion(MotionDataReader& reader, int direction, bool apply_to_current,
                         std::shared_ptr<const MotionSequence>& motion, int& frame,
                         OperatorState& op, bool& reinit, std::mutex& motion_mutex) {
    if (reader.motions.empty()) return;
    const int count = static_cast<int>(reader.motions.size());
    int next_idx = reader.current_motion_index_;
    bool found = false;
    for (int step = 0; step < count; ++step) {
      next_idx = (next_idx + direction + count) % count;
      const auto& cand = reader.motions[static_cast<size_t>(next_idx)];
      if (cand && cand->name != "stand") {
        found = true;
        break;
      }
    }
    if (!found) return;
    reader.current_motion_index_ = next_idx;
    const auto selected = reader.GetMotionShared(next_idx);
    const std::string name = selected ? selected->name : "";
    if (apply_to_current) {
      {
        std::lock_guard<std::mutex> lock(motion_mutex);
        op.play = false;
        motion = selected;
        frame = 0;
        reinit = true;
      }
      std::cout << "[ReplayPlanner] Selected clip " << next_idx << ": " << name
                << " (paused at frame 0)" << std::endl;
    } else {
      std::cout << "[ReplayPlanner] Pre-selected next clip " << next_idx << ": " << name
                << " (press X/F1 to settle & return to REPLAY)" << std::endl;
    }
  }

  void HandleGamepadReplayInput(MotionDataReader& reader,
                                std::shared_ptr<const MotionSequence>& motion, int& frame,
                                OperatorState& op, bool& reinit,
                                DataBuffer<HeadingState>& heading, bool /*has_planner*/,
                                PlannerState& planner, DataBuffer<MovementState>& movement,
                                std::mutex& motion_mutex, bool& temperature) {
    if (temperature_) {
      temperature = true;
      temperature_ = false;
    }
    if (stop_latched_.load()) {
      op.stop = true;
      SendFeedback(op, frame, motion, motion_mutex, true);
      return;
    }

    const uint16_t edges = pending_pad_edges_;
    pending_pad_edges_ = 0;
    const bool btn_r1 = (edges & (1u << 0)) != 0;
    const bool btn_l1 = (edges & (1u << 1)) != 0;
    const bool btn_f1 = (edges & (1u << 6)) != 0;
    const bool btn_a = (edges & (1u << 8)) != 0;
    const bool btn_b = (edges & (1u << 9)) != 0;
    const bool btn_x = (edges & (1u << 10)) != 0;
    const bool btn_y = (edges & (1u << 11)) != 0;
    const bool btn_right = (edges & (1u << 13)) != 0;
    const bool btn_left = (edges & (1u << 15)) != 0;
    const bool btn_toggle = btn_x || btn_f1;

    bool force_fb = false;

    if (start_latched_) {
      start_latched_ = false;
      if (ready_ && !armed_) {
        armed_ = true;
        op.start = true;
        {
          std::lock_guard<std::mutex> lock(motion_mutex);
          op.play = false;
          reinit = true;
        }
        force_fb = true;
        const std::string clip = motion ? motion->name : "";
        std::cout << "[ReplayPlanner] STANDING in REPLAY: clip=" << clip
                  << " (frame 0). A=Play | L1/R1=Switch clip | X/F1=Enter PLANNER | Select/O=Stop"
                  << std::endl;
      }
    }

    int64_t wanted = 0;
    int mode = -1;
    std::chrono::steady_clock::time_point command_stamp;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      wanted = pending_epoch_;
      mode = pending_mode_;
      command_stamp = command_stamp_;
    }

    if (!armed_) {
      if (btn_l1 || btn_r1) {
        CycleReplayMotion(reader, btn_r1 ? 1 : -1, true, motion, frame, op, reinit, motion_mutex);
      }
      SendFeedback(op, frame, motion, motion_mutex, force_fb);
      return;
    }

    const auto now = std::chrono::steady_clock::now();

    // Check REPLAY -> PLANNER epoch handoff from planner bridge.
    if (!in_planner_ && want_planner_ && wanted > epoch_ && mode == 0) {
      epoch_ = wanted;
      mode_ = 0;
      in_planner_ = true;
      active_epoch_.store(epoch_);
      active_mode_.store(0);
      pose_.SetStreamEpoch(epoch_, 1);
      {
        std::lock_guard<std::mutex> lock(motion_mutex);
        op.play = false;
        reinit = true;
      }
      switch_time_ = now;
      force_fb = true;
      std::cout << "[ReplayPlanner] Entered PLANNER (epoch=" << epoch_
                << ") | L-Stick=Walk/Strafe | R-Stick=Turn | B=Stand | L1/R1=Pre-select | X/F1=Settle->REPLAY"
                << std::endl;
    }

    if (!in_planner_) {
      // Cancel stale switch request safely if bridge did not respond in time.
      if (want_planner_ && (now - planner_req_time_) > std::chrono::milliseconds(2500)) {
        want_planner_ = false;
        ++want_planner_seq_;
        force_fb = true;
        std::cerr << "[ReplayPlanner] Planner bridge did not respond within 2.5s; staying in REPLAY."
                  << std::endl;
      }

      bool is_playing = false;
      {
        std::lock_guard<std::mutex> lock(motion_mutex);
        is_playing = op.play;
      }

      if (btn_l1 || btn_r1) {
        if (is_playing) {
          std::cout << "[ReplayPlanner] Ignored clip switch while playing; wait until the clip finishes."
                    << std::endl;
        } else if (!want_planner_) {
          CycleReplayMotion(reader, btn_r1 ? 1 : -1, true, motion, frame, op, reinit, motion_mutex);
        }
      }

      if (btn_b) {
        if (is_playing) {
          std::cout << "[ReplayPlanner] Ignored reset while playing; wait until the clip finishes."
                    << std::endl;
        } else {
          std::string name;
          {
            std::lock_guard<std::mutex> lock(motion_mutex);
            op.play = false;
            frame = 0;
            reinit = true;
            name = motion ? motion->name : "";
          }
          std::cout << "[ReplayPlanner] Reset clip " << name << " to frame 0 (paused)" << std::endl;
        }
      }

      if (btn_a) {
        if (want_planner_) {
          std::cout << "[ReplayPlanner] Switching to PLANNER; ignoring Play." << std::endl;
        } else if (!is_playing) {
          std::string name;
          size_t total = 0;
          int fcopy = 0;
          {
            std::lock_guard<std::mutex> lock(motion_mutex);
            if (motion) {
              op.play = true;
              reinit = true;
              name = motion->name;
              total = motion->timesteps;
              fcopy = frame;
            }
          }
          if (!name.empty()) {
            std::cout << "[ReplayPlanner] Playing clip " << name << " from frame " << fcopy
                      << " (" << total << " frames)" << std::endl;
          }
        }
      }

      if (btn_left || btn_right) {
        const auto cur = heading.GetDataWithTime().data;
        const HeadingState st = cur ? *cur : HeadingState();
        const double step = btn_left ? 0.1 : -0.1;
        heading.SetData(HeadingState(st.init_base_quat, st.delta_heading + step));
        std::cout << "[ReplayPlanner] Delta heading: " << (st.delta_heading + step) << " rad"
                  << std::endl;
      }

      if (btn_y) {
        std::lock_guard<std::mutex> lock(motion_mutex);
        reinit = true;
        std::cout << "[ReplayPlanner] Re-aligned heading to live IMU yaw." << std::endl;
      }

      if (btn_toggle) {
        if (is_playing) {
          std::cout << "[ReplayPlanner] Clip is playing; wait until it finishes before switching to PLANNER."
                    << std::endl;
        } else if (!want_planner_) {
          want_planner_ = true;
          ++want_planner_seq_;
          planner_req_time_ = now;
          force_fb = true;
          std::cout << "[ReplayPlanner] Requesting PLANNER mode..." << std::endl;
        }
      }

      SendFeedback(op, frame, motion, motion_mutex, force_fb);
      return;
    }

    // In PLANNER state: check PLANNER -> REPLAY settled epoch handoff (mode == 3).
    if (wanted > epoch_ && mode == 3) {
      epoch_ = wanted;
      mode_ = 3;
      in_planner_ = false;
      want_planner_ = false;
      active_epoch_.store(epoch_);
      active_mode_.store(-1);
      pose_.SetStreamEpoch(0, 0);
      std::string clip;
      {
        std::lock_guard<std::mutex> lock(motion_mutex);
        op.play = false;
        if (!reader.motions.empty()) {
          motion = reader.GetMotionShared(reader.current_motion_index_);
        }
        frame = 0;
        reinit = true;
        clip = motion ? motion->name : "";
      }
      std::cout << "[ReplayPlanner] Returned to REPLAY (epoch=" << epoch_ << "): clip=" << clip
                << " (frame 0, heading re-aligned). A=Play | L1/R1=Switch clip | X/F1=PLANNER"
                << std::endl;
      SendFeedback(op, frame, motion, motion_mutex, true);
      return;
    }

    // Handle gamepad controls while in PLANNER.
    if (btn_l1 || btn_r1) {
      CycleReplayMotion(reader, btn_r1 ? 1 : -1, false, motion, frame, op, reinit, motion_mutex);
    }
    if (btn_b) {
      ++b_press_seq_;
      force_fb = true;
      std::cout << "[ReplayPlanner] Planner stand/settle requested (B)" << std::endl;
    }
    if (btn_a) {
      std::cout << "[ReplayPlanner] In PLANNER mode; press X/F1 to settle and return to REPLAY first."
                << std::endl;
    }
    if (btn_toggle) {
      if (want_planner_) {
        want_planner_ = false;
        ++want_planner_seq_;
        force_fb = true;
        std::cout << "[ReplayPlanner] Settling PLANNER to return to REPLAY..." << std::endl;
      } else {
        std::cout << "[ReplayPlanner] Already settling to return to REPLAY..." << std::endl;
      }
    }

    pose_.handle_input(reader, motion, frame, op, reinit, heading, false, planner, movement,
                       motion_mutex, temperature);
    if (!pose_.use_zmq_stream) op.stop = true;
    auto now_stream = std::chrono::steady_clock::now();
    if (now_stream - command_stamp > std::chrono::milliseconds(1500)) {
      op.stop = true;
      std::cerr << "[ReplayPlanner] command heartbeat timeout" << std::endl;
    }
    auto stamp = pose_.GetLastUpdateTime();
    auto origin = stamp ? *stamp : switch_time_;
    if (now_stream - origin > std::chrono::milliseconds(2200)) {
      op.stop = true;
      std::cerr << "[ReplayPlanner] reference stream timeout" << std::endl;
    }
    SendFeedback(op, frame, motion, motion_mutex, force_fb);
  }

  void SendFeedback(const OperatorState& op, const int& frame,
                    const std::shared_ptr<const MotionSequence>& motion,
                    std::mutex& motion_mutex, bool force = false) {
    auto now = std::chrono::steady_clock::now();
    if (!force && (now - last_feedback_ < std::chrono::milliseconds(20))) return;
    last_feedback_ = now;
    std::lock_guard<std::mutex> snapshot_lock(motion_mutex);
    int cursor = in_planner_ ? (pose_.stream_window_start_ + std::max(0, frame - 5))
                             : (enable_gamepad_replay_ ? frame
                                                       : (pose_.stream_window_start_ + std::max(0, frame - 5)));
    char data[512];
    auto ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    int n = 0;
    if (enable_gamepad_replay_) {
      n = std::snprintf(
          data, sizeof(data),
          "{\"stamp_ns\":%lld,\"epoch\":%lld,\"mode\":%d,\"frame\":%d,"
          "\"ready\":%d,\"armed\":%d,\"play\":%d,\"stop\":%d,\"encoder\":%d,"
          "\"in_planner\":%d,\"want_planner\":%d,\"want_planner_seq\":%llu,"
          "\"b_seq\":%llu,\"pad_lx\":%.4f,\"pad_ly\":%.4f,\"pad_rx\":%.4f,\"pad_keys\":%u}",
          static_cast<long long>(ns), static_cast<long long>(epoch_), mode_, cursor,
          static_cast<int>(ready_), static_cast<int>(armed_), static_cast<int>(op.play),
          static_cast<int>(op.stop), motion ? motion->GetEncodeMode() : -1,
          static_cast<int>(in_planner_), static_cast<int>(want_planner_),
          static_cast<unsigned long long>(want_planner_seq_),
          static_cast<unsigned long long>(b_press_seq_), static_cast<double>(pad_lx_),
          static_cast<double>(pad_ly_), static_cast<double>(pad_rx_),
          static_cast<unsigned>(pad_keys_));
    } else {
      n = std::snprintf(
          data, sizeof(data),
          "{\"stamp_ns\":%lld,\"epoch\":%lld,\"mode\":%d,\"frame\":%d,"
          "\"ready\":%d,\"armed\":%d,\"play\":%d,\"stop\":%d,\"encoder\":%d}",
          static_cast<long long>(ns), static_cast<long long>(epoch_), mode_, cursor,
          static_cast<int>(ready_), static_cast<int>(armed_), static_cast<int>(op.play),
          static_cast<int>(op.stop), motion ? motion->GetEncodeMode() : -1);
    }
    if (n > 0 && n < static_cast<int>(sizeof(data))) {
      ::sendto(feedback_fd_, data, n, MSG_DONTWAIT,
               reinterpret_cast<sockaddr*>(&feedback_address_), sizeof(feedback_address_));
    }
  }

  ZMQEndpointInterface pose_;
  std::unique_ptr<ZMQPackedMessageSubscriber> command_;
  std::unique_ptr<ZMQPackedMessageSubscriber> vr3pt_;
  std::mutex command_mutex_;
  int64_t pending_epoch_ = 0;
  int64_t epoch_ = 0;
  int pending_mode_ = -1;
  int mode_ = -1;
  std::atomic<int64_t> active_epoch_{0};
  std::atomic<int> active_mode_{-1};
  bool pending_pause_ = false;
  std::chrono::steady_clock::time_point command_stamp_{};

  mutable std::mutex vr3_mutex_;
  int64_t vr3_epoch_ = 0;
  bool vr3_active_ = false;
  bool last_vr3_logged_ = false;
  std::chrono::steady_clock::time_point vr3_stamp_{};
  std::array<double, 9> vr3_pos_ = {0.2618,  0.2690,  -0.0848, 0.2618, -0.2690,
                                    -0.0848, 0.0,     0.0,     0.4398};
  std::array<double, 12> vr3_orn_ = {0.9167,  0.0899, 0.3866, 0.0454, 0.9167, -0.0899,
                                     0.3866, -0.0454, 1.0,    0.0,    0.0,     0.0};

  bool enable_gamepad_replay_ = false;
  bool in_planner_ = false;
  bool want_planner_ = false;
  uint64_t want_planner_seq_ = 0;
  uint64_t b_press_seq_ = 0;
  std::chrono::steady_clock::time_point planner_req_time_{};
  float pad_lx_ = 0.0f;
  float pad_ly_ = 0.0f;
  float pad_rx_ = 0.0f;
  float pad_ry_ = 0.0f;
  uint16_t pad_keys_ = 0;
  uint16_t pending_pad_edges_ = 0;
  std::array<bool, 16> pad_btn_fired_{};
  std::array<std::chrono::steady_clock::time_point, 16> pad_btn_last_fire_{};

  bool ready_ = false;
  bool armed_ = false;
  bool pad_seen_ = false;
  bool start_latched_ = false;
  bool temperature_ = false;
  uint16_t last_keys_ = 0;
  std::atomic<bool> stop_latched_{false};
  bool hybrid_disabled_ = false;
  std::atomic<bool> hybrid_ignored_logged_{false};
  int feedback_fd_ = -1;
  sockaddr_in feedback_address_{};
  std::chrono::steady_clock::time_point last_feedback_{};
  std::chrono::steady_clock::time_point switch_time_{};
};
