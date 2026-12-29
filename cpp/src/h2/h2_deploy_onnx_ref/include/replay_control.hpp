#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

// No robot/model dependencies: this is the same FIFO used by the deployment.
namespace h2wbc {
enum class ReplayCommandKind {
  Previous, Next, Play, Restart, Start, HeadingDelta, ReinitializeHeading,
  ToggleEncoder, ReportTemperature
};
struct ReplayCommand {
  ReplayCommandKind kind;
  double value = 0.0;
  std::uint64_t sequence = 0;
};
class ReplayCommandQueue {
 public:
  static constexpr std::size_t kCapacity = 64;
  bool Push(ReplayCommandKind kind, double value = 0.0) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failed_.load(std::memory_order_relaxed)) return false;
    if (pending_.size() >= kCapacity) {
      pending_.clear();
      failed_.store(true, std::memory_order_release);
      return false;
    }
    pending_.push_back({kind, value, ++sequence_});
    return true;
  }
  std::vector<ReplayCommand> Drain() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failed_.load(std::memory_order_relaxed)) return {};
    std::vector<ReplayCommand> result(pending_.begin(), pending_.end());
    pending_.clear();
    return result;
  }
  bool Failed() const { return failed_.load(std::memory_order_acquire); }
 private:
  mutable std::mutex mutex_;
  std::deque<ReplayCommand> pending_;
  std::atomic<bool> failed_{false};
  std::uint64_t sequence_ = 0;
};

struct ReplayTickIdentity {
  const void* motion = nullptr;
  int frame = 0;
  bool playing = false;
  std::uint64_t generation = 0;
  bool Matches(const void* current_motion, int current_frame,
               std::uint64_t current_generation) const {
    return motion == current_motion && frame == current_frame &&
           generation == current_generation;
  }
};

// Training hold freezes the cursor only; future q/dq/orientation/root remain
// the same window for paused and playing observations at a given cursor.
inline int ReplayFutureFrame(int current_frame, int frame_offset, int timesteps) {
  return std::clamp(current_frame + frame_offset, 0, timesteps - 1);
}
}  // namespace h2wbc
