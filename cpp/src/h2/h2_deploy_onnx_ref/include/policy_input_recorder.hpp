#pragma once
// Asynchronous bounded recorder for encoder input tensors.
// Single control-thread producer; all disk I/O runs on a background thread.
// Never modifies observations, commands, controller state, or safety decisions.

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

class PolicyInputRecorder {
 public:
  static constexpr size_t kDim = 1791;
  static constexpr size_t kSlots = 256;

  struct Record {
    uint64_t sequence = 0;
    uint64_t basic_index = 0;
    uint64_t monotonic_ns = 0;
    int64_t epoch = -1;
    int32_t mode = -1;
    int32_t local_frame = -1;
    int32_t stream_cursor = -1;
    uint32_t playing = 0;
    std::array<float, kDim> input{};
  };

  static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);
  // Disk layout has no ABI padding: 48-byte metadata + 1791 float32.
  static constexpr uint64_t kRecordBytes = 48 + 4 * kDim;

  static uint64_t DefaultCapBytes() noexcept {
    constexpr uint64_t kDefault = 4096ULL * 1024 * 1024;
    if (const char* s = std::getenv("H2WBC_ENCODER_CAP_BYTES"); s && *s) {
      char* end = nullptr;
      unsigned long long v = std::strtoull(s, &end, 10);
      if (end && *end == '\0' && v >= 16ULL * 1024 * 1024) {
        return static_cast<uint64_t>(v);
      }
    }
    return kDefault;
  }

  explicit PolicyInputRecorder(const std::string& directory,
                               uint64_t cap_bytes = DefaultCapBytes(),
                               uint64_t chunk_bytes = 64ULL * 1024 * 1024)
      : dir_(directory), cap_(cap_bytes), chunk_(chunk_bytes), slots_(new Record[kSlots]) {
    if (!std::filesystem::create_directory(dir_)) {
      throw std::runtime_error("capture directory already exists");
    }
    worker_ = std::thread([this] { WriteLoop(); });
  }

  ~PolicyInputRecorder() { close(); }
  PolicyInputRecorder(const PolicyInputRecorder&) = delete;

  void close() noexcept {
    done_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
  }

  void push(const float* input, size_t count, uint64_t basic_index, int64_t epoch, int32_t mode,
            int32_t frame, int32_t cursor, bool play) noexcept {
    const uint64_t seq = attempts_.fetch_add(1, std::memory_order_relaxed);
    if (count != kDim || disabled_.load(std::memory_order_relaxed) ||
        done_.load(std::memory_order_relaxed)) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const auto w = head_.load(std::memory_order_relaxed);
    if (w - tail_.load(std::memory_order_acquire) >= kSlots) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    auto& r = slots_[w % kSlots];
    r.sequence = seq;
    r.basic_index = basic_index;
    r.monotonic_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
    r.epoch = epoch;
    r.mode = mode;
    r.local_frame = frame;
    r.stream_cursor = cursor;
    r.playing = play;
    std::memcpy(r.input.data(), input, kDim * sizeof(float));
    head_.store(w + 1, std::memory_order_release);
  }

 private:
  template <class T>
  static void WriteField(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(v));
  }

  void WriteStatus(bool clean) {
    const auto tmp = dir_ / "STATUS.tmp";
    std::ofstream f(tmp);
    f << "{\"schema\":\"xvi-h2-wbc-encoder-input/v1\",\"record_bytes\":" << kRecordBytes
      << ",\"attempts\":" << attempts_.load() << ",\"written\":" << written_
      << ",\"queue_drops_or_disabled\":" << dropped_.load()
      << ",\"writer_discarded\":" << discarded_ << ",\"bytes\":" << bytes_
      << ",\"cap_bytes\":" << cap_ << ",\"disabled\":" << disabled_.load()
      << ",\"io_error\":" << io_error_ << ",\"clean_close\":" << clean << "}\n";
    f.close();
    if (f) std::filesystem::rename(tmp, dir_ / "STATUS.json");
  }

  void WriteLoop() noexcept {
    try {
      std::ofstream f;
      uint64_t chunk_size = 0;
      uint64_t chunk_id = 0;
      auto last = std::chrono::steady_clock::now();
      WriteStatus(false);
      while (!done_.load(std::memory_order_acquire) || tail_.load() != head_.load()) {
        auto t = tail_.load(std::memory_order_relaxed);
        if (t != head_.load(std::memory_order_acquire)) {
          if (disabled_.load() || bytes_ + kRecordBytes > cap_) {
            disabled_.store(true);
            ++discarded_;
          } else {
            if (!f.is_open() || chunk_size + kRecordBytes > chunk_) {
              if (f.is_open()) f.close();
              f.open(dir_ / ("encoder-" + std::to_string(chunk_id++) + ".bin"), std::ios::binary);
              if (!f) throw std::runtime_error("capture chunk open");
              chunk_size = 0;
            }
            const auto& r = slots_[t % kSlots];
            WriteField(f, r.sequence);
            WriteField(f, r.basic_index);
            WriteField(f, r.monotonic_ns);
            WriteField(f, r.epoch);
            WriteField(f, r.mode);
            WriteField(f, r.local_frame);
            WriteField(f, r.stream_cursor);
            WriteField(f, r.playing);
            f.write(reinterpret_cast<const char*>(r.input.data()), 4 * kDim);
            if (!f) throw std::runtime_error("capture chunk write");
            bytes_ += kRecordBytes;
            chunk_size += kRecordBytes;
            ++written_;
          }
          tail_.store(t + 1, std::memory_order_release);
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        auto now = std::chrono::steady_clock::now();
        if (now - last > std::chrono::seconds(1)) {
          if (f.is_open()) {
            f.flush();
            if (!f) throw std::runtime_error("capture flush");
          }
          WriteStatus(false);
          last = now;
        }
      }
      if (f.is_open()) {
        f.flush();
        if (!f) throw std::runtime_error("capture final flush");
        f.close();
      }
      WriteStatus(true);
    } catch (...) {
      io_error_ = true;
      disabled_.store(true);
      std::cerr << "[CAPTURE] Supplemental logging failed; controller and protections unchanged.\n";
      try {
        WriteStatus(false);
      } catch (...) {
      }
    }
  }

  std::filesystem::path dir_;
  uint64_t cap_;
  uint64_t chunk_;
  std::unique_ptr<Record[]> slots_;
  std::atomic<uint64_t> head_{0};
  std::atomic<uint64_t> tail_{0};
  std::atomic<uint64_t> attempts_{0};
  std::atomic<uint64_t> dropped_{0};
  std::atomic<bool> done_{false};
  std::atomic<bool> disabled_{false};
  uint64_t written_ = 0;
  uint64_t discarded_ = 0;
  uint64_t bytes_ = 0;
  bool io_error_ = false;
  std::thread worker_;
};
