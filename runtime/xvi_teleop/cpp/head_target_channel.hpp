// Copyright 2026 XVI Robotics. All rights reserved.
//
// Single-header, zero-dependency C++20 loopback IPC channel for decoupled
// 2-DOF H2 neck control inside a real-time whole-body controller.
//
// Architecture invariants:
//   1. Single physical rt/lowcmd writer: this module NEVER opens DDS. It feeds
//      bounded (pitch, yaw) targets directly into the native C++ controller.
//   2. Real-time safety: Step() performs zero heap allocations, drains at most
//      kMaxDrainPacketsPerStep non-blocking loopback datagrams, and NEVER
//      aborts or faults the body whole-body control loop.
//   3. Hard physical limits: all commands are clamped inside the Unitree H2
//      URDF neck bounds (pitch [-0.5236, 0.83775] rad, yaw [-1.7453, 1.7453]
//      rad) and routed through a time-optimal velocity/acceleration braking
//      envelope so instant target reversals cannot overshoot joint limits.
//   4. Monotonic watchdog: if valid packets cease for longer than
//      watchdog_timeout_ns (default 150 ms), the neck brakes smoothly to zero
//      velocity and holds position while the body controller keeps running.
//   5. Sign convention: +pitch looks DOWN, +yaw turns LEFT (matching H2 URDF
//      head_pitch_joint and head_yaw_joint axes).

#ifndef XVI_TELEOP_CPP_HEAD_TARGET_CHANNEL_HPP_
#define XVI_TELEOP_CPP_HEAD_TARGET_CHANNEL_HPP_

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>

namespace xvi_teleop {

// Unitree H2 URDF hard neck limits (radians).
inline constexpr double kH2UrdfHeadPitchMinRad = -0.5236;   // -30 deg (up)
inline constexpr double kH2UrdfHeadPitchMaxRad = 0.83775;   // +48 deg (down)
inline constexpr double kH2UrdfHeadYawMinRad = -1.7453;     // -100 deg (right)
inline constexpr double kH2UrdfHeadYawMaxRad = 1.7453;      // +100 deg (left)

// Hard ceiling on neck joint velocity (rad/s) and acceleration (rad/s^2).
inline constexpr double kH2HardMaxHeadSpeedRadS = 4.0;
inline constexpr double kH2HardMaxHeadAccelRadS2 = 16.0;
inline constexpr double kH2MinHeadSpeedRadS = 0.05;
inline constexpr double kH2MinHeadAccelRadS2 = 0.25;
inline constexpr double kH2RecenterMaxSpeedRadS = 0.5;
inline constexpr double kH2RecenterMaxAccelRadS2 = 2.0;

// Binary wire protocol constants (little-endian).
inline constexpr uint32_t kHeadCmdMagic = 0x48324858U;        // "XH2H"
inline constexpr uint32_t kHeadTelemetryMagic = 0x54324858U;  // "XH2T"
inline constexpr uint16_t kHeadProtocolVersion = 1U;
inline constexpr std::size_t kHeadCmdPacketBytes = 44U;
inline constexpr std::size_t kHeadTelemetryPacketBytes = 60U;
inline constexpr uint16_t kDefaultHeadIpcPort = 5588U;
inline constexpr int kMaxDrainPacketsPerStep = 64;

// Bitmask flags in HeadTargetPacket::flags.
inline constexpr uint32_t kHeadFlagSourcePose = 1U << 0;

enum class HeadCommandMode : uint16_t {
  kHold = 0,
  kTrack = 1,
  kRecenter = 2,
  kRelease = 3,
};

enum class HeadChannelState : uint16_t {
  kIdle = 0,
  kTracking = 1,
  kHolding = 2,
  kRecentering = 3,
  kHoldStale = 4,
  kReleased = 5,
};

struct HeadTargetPacket {
  uint32_t magic = kHeadCmdMagic;
  uint16_t version = kHeadProtocolVersion;
  HeadCommandMode mode = HeadCommandMode::kHold;
  uint64_t sequence = 0;
  uint32_t session_id = 0;
  uint32_t flags = 0;
  float target_pitch_rad = 0.0f;
  float target_yaw_rad = 0.0f;
  float max_speed_rad_s = 0.0f;
  float max_accel_rad_s2 = 0.0f;
  uint32_t crc32 = 0;
};

struct HeadTelemetryPacket {
  uint32_t magic = kHeadTelemetryMagic;
  uint16_t version = kHeadProtocolVersion;
  HeadChannelState state = HeadChannelState::kIdle;
  uint64_t active_sequence = 0;
  uint32_t rx_valid_count = 0;
  uint32_t rx_rejected_count = 0;
  uint32_t watchdog_trips = 0;
  uint32_t last_packet_age_ms = 0;
  float measured_pitch_rad = 0.0f;
  float measured_yaw_rad = 0.0f;
  float command_pitch_rad = 0.0f;
  float command_yaw_rad = 0.0f;
  float velocity_pitch_rad_s = 0.0f;
  float velocity_yaw_rad_s = 0.0f;
  uint32_t crc32 = 0;
};

struct HeadChannelConfig {
  uint16_t udp_port = kDefaultHeadIpcPort;
  double pitch_min_rad = -0.436332;   // -25 deg reviewed operating default
  double pitch_max_rad = 0.785398;    // +45 deg reviewed operating default
  double yaw_min_rad = -1.570796;     // -90 deg reviewed operating default
  double yaw_max_rad = 1.570796;      // +90 deg reviewed operating default
  double max_speed_rad_s = 2.0;       // smooth camera-safe default
  double max_accel_rad_s2 = 8.0;      // smooth acceleration default
  int64_t watchdog_timeout_ns = 150'000'000;  // 150 ms monotonic watchdog
  bool send_telemetry_reply = true;
};

struct HeadStepOutput {
  double command_pitch_rad = 0.0;
  double command_yaw_rad = 0.0;
  double velocity_pitch_rad_s = 0.0;
  double velocity_yaw_rad_s = 0.0;
  HeadChannelState state = HeadChannelState::kIdle;
  bool override_active = true;
  uint64_t active_sequence = 0;
  uint32_t rx_valid_count = 0;
  uint32_t rx_rejected_count = 0;
  uint32_t watchdog_trips = 0;
};

namespace detail {

inline uint16_t ReadLe16(const uint8_t* ptr) {
  return static_cast<uint16_t>(ptr[0]) |
         (static_cast<uint16_t>(ptr[1]) << 8U);
}

inline uint32_t ReadLe32(const uint8_t* ptr) {
  return static_cast<uint32_t>(ptr[0]) |
         (static_cast<uint32_t>(ptr[1]) << 8U) |
         (static_cast<uint32_t>(ptr[2]) << 16U) |
         (static_cast<uint32_t>(ptr[3]) << 24U);
}

inline uint64_t ReadLe64(const uint8_t* ptr) {
  return static_cast<uint64_t>(ReadLe32(ptr)) |
         (static_cast<uint64_t>(ReadLe32(ptr + 4)) << 32U);
}

inline float ReadLeFloat(const uint8_t* ptr) {
  const uint32_t bits = ReadLe32(ptr);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

inline void WriteLe16(uint8_t* ptr, uint16_t value) {
  ptr[0] = static_cast<uint8_t>(value & 0xFFU);
  ptr[1] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
}

inline void WriteLe32(uint8_t* ptr, uint32_t value) {
  ptr[0] = static_cast<uint8_t>(value & 0xFFU);
  ptr[1] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
  ptr[2] = static_cast<uint8_t>((value >> 16U) & 0xFFU);
  ptr[3] = static_cast<uint8_t>((value >> 24U) & 0xFFU);
}

inline void WriteLe64(uint8_t* ptr, uint64_t value) {
  WriteLe32(ptr, static_cast<uint32_t>(value & 0xFFFFFFFFULL));
  WriteLe32(ptr + 4, static_cast<uint32_t>((value >> 32U) & 0xFFFFFFFFULL));
}

inline void WriteLeFloat(uint8_t* ptr, float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  WriteLe32(ptr, bits);
}

// Standard IEEE 802.3 CRC-32 (matches Python zlib.crc32).
inline uint32_t ComputeCrc32(const uint8_t* data, std::size_t length) {
  uint32_t crc = 0xFFFFFFFFU;
  for (std::size_t i = 0; i < length; ++i) {
    crc ^= static_cast<uint32_t>(data[i]);
    for (int bit = 0; bit < 8; ++bit) {
      const uint32_t mask = -(crc & 1U);
      crc = (crc >> 1U) ^ (0xEDB88320U & mask);
    }
  }
  return ~crc;
}

// IEEE-754 bit-level finiteness checks remain sound even when compiled with
// -ffast-math (which allows optimizers to fold std::isfinite() to true).
inline bool IsFiniteFloat(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits & 0x7F800000U) != 0x7F800000U;
}

inline bool IsFiniteDouble(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

inline double ClampFinite(double value, double lo, double hi, double fallback) {
  if (!IsFiniteDouble(value)) {
    return std::clamp(fallback, lo, hi);
  }
  return std::clamp(value, lo, hi);
}

// Time-optimal bounded velocity/acceleration braking step for one joint.
//
// The boundary braking envelope reserves a full 50 ms tick of travel margin
// before hard bounds so sudden target reversals at maximum speed cannot
// overshoot [lo, hi].
inline void StepAxisBounded(double position, double velocity, double desired,
                            double lo, double hi, double max_speed,
                            double max_accel, double dt, double* out_position,
                            double* out_velocity) {
  const double clamped_desired = std::clamp(desired, lo, hi);
  if (dt <= 0.0) {
    *out_position = std::clamp(position, lo, hi);
    *out_velocity = velocity;
    return;
  }
  const double error = clamped_desired - position;
  const double stop_speed =
      std::sqrt((max_accel * dt) * (max_accel * dt) +
                2.0 * max_accel * std::abs(error)) -
      max_accel * dt;
  double requested_vel = std::copysign(stop_speed, error);
  requested_vel = std::clamp(requested_vel, -max_speed, max_speed);

  double next_vel = std::clamp(requested_vel, velocity - max_accel * dt,
                               velocity + max_accel * dt);

  const auto boundary_envelope = [max_accel, dt](double distance) {
    const double margin = max_accel * (0.05 + dt);
    return std::sqrt(margin * margin +
                     2.0 * max_accel * std::max(0.0, distance)) -
           margin;
  };
  const double lower_vel_limit = -boundary_envelope(position - lo);
  const double upper_vel_limit = boundary_envelope(hi - position);
  next_vel = std::clamp(next_vel, lower_vel_limit, upper_vel_limit);

  const double next_pos = std::clamp(position + next_vel * dt, lo, hi);
  if ((next_pos <= lo && next_vel < 0.0) ||
      (next_pos >= hi && next_vel > 0.0)) {
    next_vel = 0.0;
  }
  *out_position = next_pos;
  *out_velocity = next_vel;
}

inline void BrakeAxisToZero(double position, double velocity, double lo,
                            double hi, double max_accel, double dt,
                            double* out_position, double* out_velocity) {
  if (dt <= 0.0) {
    *out_position = std::clamp(position, lo, hi);
    *out_velocity = velocity;
    return;
  }
  const double dv = max_accel * dt;
  double next_vel = 0.0;
  if (std::abs(velocity) > dv) {
    next_vel = velocity - std::copysign(dv, velocity);
  }
  const double next_pos = std::clamp(position + next_vel * dt, lo, hi);
  if ((next_pos <= lo && next_vel < 0.0) ||
      (next_pos >= hi && next_vel > 0.0)) {
    next_vel = 0.0;
  }
  *out_position = next_pos;
  *out_velocity = next_vel;
}

}  // namespace detail

[[nodiscard]] inline int64_t MonotonicNowNs() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

[[nodiscard]] inline std::array<uint8_t, kHeadCmdPacketBytes>
EncodeHeadTargetPacket(const HeadTargetPacket& packet) {
  std::array<uint8_t, kHeadCmdPacketBytes> buf{};
  detail::WriteLe32(buf.data() + 0, kHeadCmdMagic);
  detail::WriteLe16(buf.data() + 4, kHeadProtocolVersion);
  detail::WriteLe16(buf.data() + 6, static_cast<uint16_t>(packet.mode));
  detail::WriteLe64(buf.data() + 8, packet.sequence);
  detail::WriteLe32(buf.data() + 16, packet.session_id);
  detail::WriteLe32(buf.data() + 20, packet.flags);
  detail::WriteLeFloat(buf.data() + 24, packet.target_pitch_rad);
  detail::WriteLeFloat(buf.data() + 28, packet.target_yaw_rad);
  detail::WriteLeFloat(buf.data() + 32, packet.max_speed_rad_s);
  detail::WriteLeFloat(buf.data() + 36, packet.max_accel_rad_s2);
  const uint32_t crc =
      detail::ComputeCrc32(buf.data(), kHeadCmdPacketBytes - 4U);
  detail::WriteLe32(buf.data() + 40, crc);
  return buf;
}

[[nodiscard]] inline std::optional<HeadTargetPacket> DecodeHeadTargetPacket(
    const uint8_t* data, std::size_t size) {
  if (data == nullptr || size != kHeadCmdPacketBytes) {
    return std::nullopt;
  }
  const uint32_t magic = detail::ReadLe32(data + 0);
  const uint16_t version = detail::ReadLe16(data + 4);
  if (magic != kHeadCmdMagic || version != kHeadProtocolVersion) {
    return std::nullopt;
  }
  const uint32_t expected_crc =
      detail::ComputeCrc32(data, kHeadCmdPacketBytes - 4U);
  const uint32_t wire_crc = detail::ReadLe32(data + 40);
  if (wire_crc != expected_crc) {
    return std::nullopt;
  }
  const uint16_t raw_mode = detail::ReadLe16(data + 6);
  if (raw_mode > static_cast<uint16_t>(HeadCommandMode::kRelease)) {
    return std::nullopt;
  }
  HeadTargetPacket packet;
  packet.magic = magic;
  packet.version = version;
  packet.mode = static_cast<HeadCommandMode>(raw_mode);
  packet.sequence = detail::ReadLe64(data + 8);
  packet.session_id = detail::ReadLe32(data + 16);
  packet.flags = detail::ReadLe32(data + 20);
  packet.target_pitch_rad = detail::ReadLeFloat(data + 24);
  packet.target_yaw_rad = detail::ReadLeFloat(data + 28);
  packet.max_speed_rad_s = detail::ReadLeFloat(data + 32);
  packet.max_accel_rad_s2 = detail::ReadLeFloat(data + 36);
  packet.crc32 = wire_crc;

  if (packet.sequence == 0 || packet.session_id == 0) {
    return std::nullopt;
  }
  if (!detail::IsFiniteFloat(packet.target_pitch_rad) ||
      !detail::IsFiniteFloat(packet.target_yaw_rad) ||
      !detail::IsFiniteFloat(packet.max_speed_rad_s) ||
      !detail::IsFiniteFloat(packet.max_accel_rad_s2) ||
      packet.max_speed_rad_s < 0.0f || packet.max_accel_rad_s2 < 0.0f) {
    return std::nullopt;
  }
  return packet;
}

[[nodiscard]] inline std::array<uint8_t, kHeadTelemetryPacketBytes>
EncodeHeadTelemetryPacket(const HeadTelemetryPacket& packet) {
  std::array<uint8_t, kHeadTelemetryPacketBytes> buf{};
  detail::WriteLe32(buf.data() + 0, kHeadTelemetryMagic);
  detail::WriteLe16(buf.data() + 4, kHeadProtocolVersion);
  detail::WriteLe16(buf.data() + 6, static_cast<uint16_t>(packet.state));
  detail::WriteLe64(buf.data() + 8, packet.active_sequence);
  detail::WriteLe32(buf.data() + 16, packet.rx_valid_count);
  detail::WriteLe32(buf.data() + 20, packet.rx_rejected_count);
  detail::WriteLe32(buf.data() + 24, packet.watchdog_trips);
  detail::WriteLe32(buf.data() + 28, packet.last_packet_age_ms);
  detail::WriteLeFloat(buf.data() + 32, packet.measured_pitch_rad);
  detail::WriteLeFloat(buf.data() + 36, packet.measured_yaw_rad);
  detail::WriteLeFloat(buf.data() + 40, packet.command_pitch_rad);
  detail::WriteLeFloat(buf.data() + 44, packet.command_yaw_rad);
  detail::WriteLeFloat(buf.data() + 48, packet.velocity_pitch_rad_s);
  detail::WriteLeFloat(buf.data() + 52, packet.velocity_yaw_rad_s);
  const uint32_t crc =
      detail::ComputeCrc32(buf.data(), kHeadTelemetryPacketBytes - 4U);
  detail::WriteLe32(buf.data() + 56, crc);
  return buf;
}

[[nodiscard]] inline std::optional<HeadTelemetryPacket>
DecodeHeadTelemetryPacket(const uint8_t* data, std::size_t size) {
  if (data == nullptr || size != kHeadTelemetryPacketBytes) {
    return std::nullopt;
  }
  const uint32_t magic = detail::ReadLe32(data + 0);
  const uint16_t version = detail::ReadLe16(data + 4);
  if (magic != kHeadTelemetryMagic || version != kHeadProtocolVersion) {
    return std::nullopt;
  }
  const uint32_t expected_crc =
      detail::ComputeCrc32(data, kHeadTelemetryPacketBytes - 4U);
  const uint32_t wire_crc = detail::ReadLe32(data + 56);
  if (wire_crc != expected_crc) {
    return std::nullopt;
  }
  const uint16_t raw_state = detail::ReadLe16(data + 6);
  if (raw_state > static_cast<uint16_t>(HeadChannelState::kReleased)) {
    return std::nullopt;
  }
  HeadTelemetryPacket packet;
  packet.magic = magic;
  packet.version = version;
  packet.state = static_cast<HeadChannelState>(raw_state);
  packet.active_sequence = detail::ReadLe64(data + 8);
  packet.rx_valid_count = detail::ReadLe32(data + 16);
  packet.rx_rejected_count = detail::ReadLe32(data + 20);
  packet.watchdog_trips = detail::ReadLe32(data + 24);
  packet.last_packet_age_ms = detail::ReadLe32(data + 28);
  packet.measured_pitch_rad = detail::ReadLeFloat(data + 32);
  packet.measured_yaw_rad = detail::ReadLeFloat(data + 36);
  packet.command_pitch_rad = detail::ReadLeFloat(data + 40);
  packet.command_yaw_rad = detail::ReadLeFloat(data + 44);
  packet.velocity_pitch_rad_s = detail::ReadLeFloat(data + 48);
  packet.velocity_yaw_rad_s = detail::ReadLeFloat(data + 52);
  packet.crc32 = wire_crc;
  return packet;
}

// Non-blocking, loopback-only UDP head target receiver and trajectory filter.
//
// Designed to live directly inside the real-time whole-body control loop
// (e.g. H2Controller::Control @ 50 Hz) with zero mutexes and zero heap allocations
// on the hot path.
class HeadTargetChannel {
 public:
  explicit HeadTargetChannel(const HeadChannelConfig& config = {})
      : config_(SanitizeConfig(config)) {}

  ~HeadTargetChannel() { Close(); }

  HeadTargetChannel(const HeadTargetChannel&) = delete;
  HeadTargetChannel& operator=(const HeadTargetChannel&) = delete;

  // Binds a non-blocking IPv4 loopback UDP socket. Pass udp_port == 0 to let
  // the OS assign an ephemeral port (useful for unit tests).
  [[nodiscard]] bool Open() {
    if (socket_fd_ >= 0) {
      return true;
    }
    const int fd = ::socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
      return false;
    }
    const int reuse = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    const int rcvbuf = 65536;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(config_.udp_port);
    if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd);
      return false;
    }
    sockaddr_in bound{};
    socklen_t bound_len = sizeof(bound);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &bound_len) == 0) {
      bound_port_ = ntohs(bound.sin_port);
    } else {
      bound_port_ = config_.udp_port;
    }
    socket_fd_ = fd;
    return true;
  }

  void Close() {
    if (socket_fd_ >= 0) {
      ::close(socket_fd_);
      socket_fd_ = -1;
    }
    bound_port_ = 0;
  }

  [[nodiscard]] bool is_open() const { return socket_fd_ >= 0; }
  [[nodiscard]] uint16_t bound_port() const { return bound_port_; }
  [[nodiscard]] const HeadChannelConfig& config() const { return config_; }

  // Resets trajectory state so the next Step() re-engages bumplessly from the
  // robot's measured neck joint angles.
  void ResetTrajectory() {
    initialized_ = false;
    velocity_pitch_ = 0.0;
    velocity_yaw_ = 0.0;
  }

  // Feeds a decoded packet directly (for deterministic offline tests without
  // sockets). Enforces the exact same sequence/session rules as UDP ingress.
  bool IngestPacket(const HeadTargetPacket& packet, int64_t now_ns) {
    if (packet.sequence == 0 || packet.session_id == 0 ||
        !detail::IsFiniteFloat(packet.target_pitch_rad) ||
        !detail::IsFiniteFloat(packet.target_yaw_rad) ||
        !detail::IsFiniteFloat(packet.max_speed_rad_s) ||
        !detail::IsFiniteFloat(packet.max_accel_rad_s2) ||
        packet.max_speed_rad_s < 0.0f || packet.max_accel_rad_s2 < 0.0f) {
      ++rx_rejected_count_;
      return false;
    }
    if (has_packet_ && packet.session_id == active_session_id_ &&
        packet.sequence <= active_sequence_) {
      ++rx_rejected_count_;
      return false;
    }
    active_session_id_ = packet.session_id;
    active_sequence_ = packet.sequence;
    latest_packet_ = packet;
    has_packet_ = true;
    last_valid_rx_ns_ = now_ns;
    stale_latched_ = false;
    ++rx_valid_count_;
    return true;
  }

  // Advances the head controller by one control tick.
  // Never throws, never allocates, never returns an error that aborts body WBC.
  [[nodiscard]] HeadStepOutput Step(double measured_pitch_rad,
                                    double measured_yaw_rad, double dt_sec,
                                    int64_t now_ns) {
    const double safe_dt =
        detail::IsFiniteDouble(dt_sec) ? std::clamp(dt_sec, 0.0, 0.05) : 0.0;
    const double clamped_measured_pitch = detail::ClampFinite(
        measured_pitch_rad, config_.pitch_min_rad, config_.pitch_max_rad, 0.0);
    const double clamped_measured_yaw = detail::ClampFinite(
        measured_yaw_rad, config_.yaw_min_rad, config_.yaw_max_rad, 0.0);

    if (!initialized_) {
      command_pitch_ = clamped_measured_pitch;
      command_yaw_ = clamped_measured_yaw;
      velocity_pitch_ = 0.0;
      velocity_yaw_ = 0.0;
      initialized_ = true;
    }

    DrainSocket(now_ns);

    bool override_active = true;
    if (!has_packet_) {
      state_ = HeadChannelState::kIdle;
      detail::BrakeAxisToZero(command_pitch_, velocity_pitch_,
                              config_.pitch_min_rad, config_.pitch_max_rad,
                              config_.max_accel_rad_s2, safe_dt,
                              &command_pitch_, &velocity_pitch_);
      detail::BrakeAxisToZero(command_yaw_, velocity_yaw_, config_.yaw_min_rad,
                              config_.yaw_max_rad, config_.max_accel_rad_s2,
                              safe_dt, &command_yaw_, &velocity_yaw_);
    } else if (latest_packet_.mode == HeadCommandMode::kRelease) {
      state_ = HeadChannelState::kReleased;
      override_active = false;
      command_pitch_ = clamped_measured_pitch;
      command_yaw_ = clamped_measured_yaw;
      velocity_pitch_ = 0.0;
      velocity_yaw_ = 0.0;
    } else if (now_ns < last_valid_rx_ns_ ||
               (now_ns - last_valid_rx_ns_) > config_.watchdog_timeout_ns) {
      if (!stale_latched_) {
        stale_latched_ = true;
        ++watchdog_trips_;
      }
      state_ = HeadChannelState::kHoldStale;
      detail::BrakeAxisToZero(command_pitch_, velocity_pitch_,
                              config_.pitch_min_rad, config_.pitch_max_rad,
                              config_.max_accel_rad_s2, safe_dt,
                              &command_pitch_, &velocity_pitch_);
      detail::BrakeAxisToZero(command_yaw_, velocity_yaw_, config_.yaw_min_rad,
                              config_.yaw_max_rad, config_.max_accel_rad_s2,
                              safe_dt, &command_yaw_, &velocity_yaw_);
    } else {
      switch (latest_packet_.mode) {
        case HeadCommandMode::kHold: {
          state_ = HeadChannelState::kHolding;
          detail::BrakeAxisToZero(command_pitch_, velocity_pitch_,
                                  config_.pitch_min_rad, config_.pitch_max_rad,
                                  config_.max_accel_rad_s2, safe_dt,
                                  &command_pitch_, &velocity_pitch_);
          detail::BrakeAxisToZero(command_yaw_, velocity_yaw_,
                                  config_.yaw_min_rad, config_.yaw_max_rad,
                                  config_.max_accel_rad_s2, safe_dt,
                                  &command_yaw_, &velocity_yaw_);
          break;
        }
        case HeadCommandMode::kTrack: {
          state_ = HeadChannelState::kTracking;
          const double req_speed =
              latest_packet_.max_speed_rad_s > 0.0f
                  ? std::clamp(static_cast<double>(latest_packet_.max_speed_rad_s),
                               kH2MinHeadSpeedRadS, config_.max_speed_rad_s)
                  : config_.max_speed_rad_s;
          const double req_accel =
              latest_packet_.max_accel_rad_s2 > 0.0f
                  ? std::clamp(static_cast<double>(latest_packet_.max_accel_rad_s2),
                               kH2MinHeadAccelRadS2, config_.max_accel_rad_s2)
                  : config_.max_accel_rad_s2;
          detail::StepAxisBounded(command_pitch_, velocity_pitch_,
                                  static_cast<double>(latest_packet_.target_pitch_rad),
                                  config_.pitch_min_rad, config_.pitch_max_rad,
                                  req_speed, req_accel, safe_dt,
                                  &command_pitch_, &velocity_pitch_);
          detail::StepAxisBounded(command_yaw_, velocity_yaw_,
                                  static_cast<double>(latest_packet_.target_yaw_rad),
                                  config_.yaw_min_rad, config_.yaw_max_rad,
                                  req_speed, req_accel, safe_dt, &command_yaw_,
                                  &velocity_yaw_);
          break;
        }
        case HeadCommandMode::kRecenter: {
          state_ = HeadChannelState::kRecentering;
          const double recenter_speed =
              std::min(kH2RecenterMaxSpeedRadS, config_.max_speed_rad_s);
          const double recenter_accel =
              std::min(kH2RecenterMaxAccelRadS2, config_.max_accel_rad_s2);
          detail::StepAxisBounded(command_pitch_, velocity_pitch_, 0.0,
                                  config_.pitch_min_rad, config_.pitch_max_rad,
                                  recenter_speed, recenter_accel, safe_dt,
                                  &command_pitch_, &velocity_pitch_);
          detail::StepAxisBounded(command_yaw_, velocity_yaw_, 0.0,
                                  config_.yaw_min_rad, config_.yaw_max_rad,
                                  recenter_speed, recenter_accel, safe_dt,
                                  &command_yaw_, &velocity_yaw_);
          break;
        }
        case HeadCommandMode::kRelease: {
          state_ = HeadChannelState::kReleased;
          override_active = false;
          break;
        }
      }
    }

    if (config_.send_telemetry_reply && has_reply_peer_ && socket_fd_ >= 0) {
      SendTelemetryReply(clamped_measured_pitch, clamped_measured_yaw, now_ns);
    }

    HeadStepOutput output;
    output.command_pitch_rad = command_pitch_;
    output.command_yaw_rad = command_yaw_;
    output.velocity_pitch_rad_s = velocity_pitch_;
    output.velocity_yaw_rad_s = velocity_yaw_;
    output.state = state_;
    output.override_active = override_active;
    output.active_sequence = active_sequence_;
    output.rx_valid_count = rx_valid_count_;
    output.rx_rejected_count = rx_rejected_count_;
    output.watchdog_trips = watchdog_trips_;
    return output;
  }

 private:
  static HeadChannelConfig SanitizeConfig(HeadChannelConfig cfg) {
    cfg.pitch_min_rad = detail::ClampFinite(
        cfg.pitch_min_rad, kH2UrdfHeadPitchMinRad, kH2UrdfHeadPitchMaxRad,
        kH2UrdfHeadPitchMinRad);
    cfg.pitch_max_rad = detail::ClampFinite(
        cfg.pitch_max_rad, kH2UrdfHeadPitchMinRad, kH2UrdfHeadPitchMaxRad,
        kH2UrdfHeadPitchMaxRad);
    if (cfg.pitch_min_rad >= cfg.pitch_max_rad) {
      cfg.pitch_min_rad = kH2UrdfHeadPitchMinRad;
      cfg.pitch_max_rad = kH2UrdfHeadPitchMaxRad;
    }

    cfg.yaw_min_rad = detail::ClampFinite(cfg.yaw_min_rad, kH2UrdfHeadYawMinRad,
                                          kH2UrdfHeadYawMaxRad,
                                          kH2UrdfHeadYawMinRad);
    cfg.yaw_max_rad = detail::ClampFinite(cfg.yaw_max_rad, kH2UrdfHeadYawMinRad,
                                          kH2UrdfHeadYawMaxRad,
                                          kH2UrdfHeadYawMaxRad);
    if (cfg.yaw_min_rad >= cfg.yaw_max_rad) {
      cfg.yaw_min_rad = kH2UrdfHeadYawMinRad;
      cfg.yaw_max_rad = kH2UrdfHeadYawMaxRad;
    }

    cfg.max_speed_rad_s =
        detail::ClampFinite(cfg.max_speed_rad_s, kH2MinHeadSpeedRadS,
                            kH2HardMaxHeadSpeedRadS, 2.0);
    cfg.max_accel_rad_s2 =
        detail::ClampFinite(cfg.max_accel_rad_s2, kH2MinHeadAccelRadS2,
                            kH2HardMaxHeadAccelRadS2, 8.0);
    if (cfg.watchdog_timeout_ns < 20'000'000 ||
        cfg.watchdog_timeout_ns > 2'000'000'000) {
      cfg.watchdog_timeout_ns = 150'000'000;
    }
    return cfg;
  }

  void DrainSocket(int64_t now_ns) {
    if (socket_fd_ < 0) {
      return;
    }
    std::array<uint8_t, 128> raw_buf{};
    for (int i = 0; i < kMaxDrainPacketsPerStep; ++i) {
      sockaddr_in peer{};
      socklen_t peer_len = sizeof(peer);
      const ssize_t n = ::recvfrom(
          socket_fd_, raw_buf.data(), raw_buf.size(), MSG_DONTWAIT,
          reinterpret_cast<sockaddr*>(&peer), &peer_len);
      if (n < 0) {
        break;
      }
      if (peer.sin_family != AF_INET ||
          ntohl(peer.sin_addr.s_addr) != INADDR_LOOPBACK) {
        ++rx_rejected_count_;
        continue;
      }
      const auto decoded =
          DecodeHeadTargetPacket(raw_buf.data(), static_cast<std::size_t>(n));
      if (!decoded.has_value()) {
        ++rx_rejected_count_;
        continue;
      }
      if (IngestPacket(*decoded, now_ns)) {
        reply_peer_ = peer;
        has_reply_peer_ = true;
      }
    }
  }

  void SendTelemetryReply(double measured_pitch_rad, double measured_yaw_rad,
                          int64_t now_ns) const {
    HeadTelemetryPacket pkt;
    pkt.state = state_;
    pkt.active_sequence = active_sequence_;
    pkt.rx_valid_count = rx_valid_count_;
    pkt.rx_rejected_count = rx_rejected_count_;
    pkt.watchdog_trips = watchdog_trips_;
    if (has_packet_ && now_ns >= last_valid_rx_ns_) {
      const int64_t age_ms = (now_ns - last_valid_rx_ns_) / 1'000'000;
      pkt.last_packet_age_ms = static_cast<uint32_t>(
          std::min<int64_t>(age_ms, std::numeric_limits<uint32_t>::max()));
    } else {
      pkt.last_packet_age_ms = 0;
    }
    pkt.measured_pitch_rad = static_cast<float>(measured_pitch_rad);
    pkt.measured_yaw_rad = static_cast<float>(measured_yaw_rad);
    pkt.command_pitch_rad = static_cast<float>(command_pitch_);
    pkt.command_yaw_rad = static_cast<float>(command_yaw_);
    pkt.velocity_pitch_rad_s = static_cast<float>(velocity_pitch_);
    pkt.velocity_yaw_rad_s = static_cast<float>(velocity_yaw_);

    const auto encoded = EncodeHeadTelemetryPacket(pkt);
    (void)::sendto(socket_fd_, encoded.data(), encoded.size(), MSG_DONTWAIT,
                   reinterpret_cast<const sockaddr*>(&reply_peer_),
                   sizeof(reply_peer_));
  }

  HeadChannelConfig config_;
  int socket_fd_ = -1;
  uint16_t bound_port_ = 0;

  bool initialized_ = false;
  bool has_packet_ = false;
  bool stale_latched_ = false;
  uint32_t active_session_id_ = 0;
  uint64_t active_sequence_ = 0;
  int64_t last_valid_rx_ns_ = 0;
  HeadTargetPacket latest_packet_{};
  HeadChannelState state_ = HeadChannelState::kIdle;

  double command_pitch_ = 0.0;
  double command_yaw_ = 0.0;
  double velocity_pitch_ = 0.0;
  double velocity_yaw_ = 0.0;

  uint32_t rx_valid_count_ = 0;
  uint32_t rx_rejected_count_ = 0;
  uint32_t watchdog_trips_ = 0;

  sockaddr_in reply_peer_{};
  bool has_reply_peer_ = false;
};

}  // namespace xvi_teleop

#endif  // XVI_TELEOP_CPP_HEAD_TARGET_CHANNEL_HPP_
