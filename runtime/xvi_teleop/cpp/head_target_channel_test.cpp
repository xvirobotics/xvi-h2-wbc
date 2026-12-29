// Copyright 2026 XVI Robotics. All rights reserved.
//
// Unit tests for HeadTargetChannel: binary protocol + CRC32 validation,
// URDF clamping, bumpless engagement, reversal braking without overshoot,
// 150 ms monotonic watchdog, recenter convergence, release handoff, and
// real loopback UDP round-trip with bidirectional telemetry.

#include "head_target_channel.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <thread>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                  \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                << std::endl;                                              \
      ++g_failures;                                                        \
    }                                                                      \
  } while (false)

#define EXPECT_NEAR(lhs, rhs, tol)                                         \
  do {                                                                     \
    if (std::abs((lhs) - (rhs)) > (tol)) {                                 \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": |" #lhs    \
                << " (" << (lhs) << ") - " #rhs " (" << (rhs)              \
                << ")| > " << (tol) << std::endl;                          \
      ++g_failures;                                                        \
    }                                                                      \
  } while (false)

void TestPacketCodecAndValidation() {
  using namespace xvi_teleop;

  HeadTargetPacket pkt;
  pkt.mode = HeadCommandMode::kTrack;
  pkt.sequence = 42;
  pkt.session_id = 0x12345678U;
  pkt.flags = kHeadFlagSourcePose;
  pkt.target_pitch_rad = 0.25f;
  pkt.target_yaw_rad = -0.75f;
  pkt.max_speed_rad_s = 1.5f;
  pkt.max_accel_rad_s2 = 6.0f;

  auto raw = EncodeHeadTargetPacket(pkt);
  EXPECT_TRUE(raw.size() == kHeadCmdPacketBytes);
  EXPECT_TRUE(raw[0] == 'X' && raw[1] == 'H' && raw[2] == '2' && raw[3] == 'H');

  const auto decoded = DecodeHeadTargetPacket(raw.data(), raw.size());
  EXPECT_TRUE(decoded.has_value());
  if (decoded.has_value()) {
    EXPECT_TRUE(decoded->mode == HeadCommandMode::kTrack);
    EXPECT_TRUE(decoded->sequence == 42U);
    EXPECT_TRUE(decoded->session_id == 0x12345678U);
    EXPECT_TRUE(decoded->flags == kHeadFlagSourcePose);
    EXPECT_NEAR(decoded->target_pitch_rad, 0.25f, 1e-6f);
    EXPECT_NEAR(decoded->target_yaw_rad, -0.75f, 1e-6f);
    EXPECT_NEAR(decoded->max_speed_rad_s, 1.5f, 1e-6f);
    EXPECT_NEAR(decoded->max_accel_rad_s2, 6.0f, 1e-6f);
  }

  // Flip a single bit -> CRC must reject.
  auto corrupted = raw;
  corrupted[25] ^= 0x04U;
  EXPECT_TRUE(!DecodeHeadTargetPacket(corrupted.data(), corrupted.size()).has_value());

  // Wrong length -> reject.
  EXPECT_TRUE(!DecodeHeadTargetPacket(raw.data(), raw.size() - 1).has_value());

  // NaN target -> reject even with valid CRC.
  HeadTargetPacket nan_pkt = pkt;
  nan_pkt.target_pitch_rad = std::numeric_limits<float>::quiet_NaN();
  const auto nan_raw = EncodeHeadTargetPacket(nan_pkt);
  EXPECT_TRUE(!DecodeHeadTargetPacket(nan_raw.data(), nan_raw.size()).has_value());

  // Sequence 0 or session 0 -> reject.
  HeadTargetPacket zero_seq = pkt;
  zero_seq.sequence = 0;
  const auto zero_raw = EncodeHeadTargetPacket(zero_seq);
  EXPECT_TRUE(!DecodeHeadTargetPacket(zero_raw.data(), zero_raw.size()).has_value());

  // Telemetry packet round-trip.
  HeadTelemetryPacket tel;
  tel.state = HeadChannelState::kTracking;
  tel.active_sequence = 99;
  tel.rx_valid_count = 10;
  tel.rx_rejected_count = 2;
  tel.watchdog_trips = 1;
  tel.last_packet_age_ms = 12;
  tel.measured_pitch_rad = 0.1f;
  tel.measured_yaw_rad = -0.2f;
  tel.command_pitch_rad = 0.15f;
  tel.command_yaw_rad = -0.25f;
  tel.velocity_pitch_rad_s = 0.3f;
  tel.velocity_yaw_rad_s = -0.4f;
  const auto tel_raw = EncodeHeadTelemetryPacket(tel);
  EXPECT_TRUE(tel_raw.size() == kHeadTelemetryPacketBytes);
  const auto tel_dec = DecodeHeadTelemetryPacket(tel_raw.data(), tel_raw.size());
  EXPECT_TRUE(tel_dec.has_value());
  if (tel_dec.has_value()) {
    EXPECT_TRUE(tel_dec->state == HeadChannelState::kTracking);
    EXPECT_TRUE(tel_dec->active_sequence == 99U);
    EXPECT_NEAR(tel_dec->command_yaw_rad, -0.25f, 1e-6f);
  }
}

void TestBumplessAndUrdfHardClamping() {
  using namespace xvi_teleop;

  // Attempt to configure limits beyond H2 URDF -> must clamp to URDF bounds.
  HeadChannelConfig cfg;
  cfg.pitch_min_rad = -5.0;
  cfg.pitch_max_rad = 5.0;
  cfg.yaw_min_rad = -10.0;
  cfg.yaw_max_rad = 10.0;
  cfg.max_speed_rad_s = 100.0;
  cfg.max_accel_rad_s2 = 500.0;
  cfg.send_telemetry_reply = false;

  HeadTargetChannel ch(cfg);
  EXPECT_NEAR(ch.config().pitch_min_rad, kH2UrdfHeadPitchMinRad, 1e-9);
  EXPECT_NEAR(ch.config().pitch_max_rad, kH2UrdfHeadPitchMaxRad, 1e-9);
  EXPECT_NEAR(ch.config().yaw_min_rad, kH2UrdfHeadYawMinRad, 1e-9);
  EXPECT_NEAR(ch.config().yaw_max_rad, kH2UrdfHeadYawMaxRad, 1e-9);
  EXPECT_NEAR(ch.config().max_speed_rad_s, kH2HardMaxHeadSpeedRadS, 1e-9);

  // Bumpless idle start from measured non-zero neck angle.
  const int64_t t0 = 1'000'000'000LL;
  const auto idle = ch.Step(0.30, -0.40, 0.02, t0);
  EXPECT_TRUE(idle.state == HeadChannelState::kIdle);
  EXPECT_NEAR(idle.command_pitch_rad, 0.30, 1e-9);
  EXPECT_NEAR(idle.command_yaw_rad, -0.40, 1e-9);

  // Command way outside URDF limits -> must never exceed URDF limits even
  // under rapid reversal.
  int64_t now = t0;
  uint64_t seq = 1;
  for (int step = 0; step < 200; ++step) {
    now += 20'000'000LL;
    HeadTargetPacket pkt;
    pkt.mode = HeadCommandMode::kTrack;
    pkt.sequence = seq++;
    pkt.session_id = 77;
    pkt.target_pitch_rad = (step < 100) ? 3.0f : -3.0f;
    pkt.target_yaw_rad = (step < 100) ? 4.0f : -4.0f;
    EXPECT_TRUE(ch.IngestPacket(pkt, now));
    const auto out = ch.Step(0.0, 0.0, 0.02, now);
    EXPECT_TRUE(out.command_pitch_rad >= kH2UrdfHeadPitchMinRad - 1e-9);
    EXPECT_TRUE(out.command_pitch_rad <= kH2UrdfHeadPitchMaxRad + 1e-9);
    EXPECT_TRUE(out.command_yaw_rad >= kH2UrdfHeadYawMinRad - 1e-9);
    EXPECT_TRUE(out.command_yaw_rad <= kH2UrdfHeadYawMaxRad + 1e-9);
    EXPECT_TRUE(std::abs(out.velocity_pitch_rad_s) <=
                kH2HardMaxHeadSpeedRadS + 1e-9);
    EXPECT_TRUE(std::abs(out.velocity_yaw_rad_s) <=
                kH2HardMaxHeadSpeedRadS + 1e-9);
  }
}

void TestWatchdogAndRecenterAndReplayRejection() {
  using namespace xvi_teleop;

  HeadChannelConfig cfg;
  cfg.watchdog_timeout_ns = 150'000'000LL;
  cfg.send_telemetry_reply = false;
  HeadTargetChannel ch(cfg);

  int64_t now = 5'000'000'000LL;
  (void)ch.Step(0.0, 0.0, 0.02, now);

  HeadTargetPacket pkt;
  pkt.mode = HeadCommandMode::kTrack;
  pkt.sequence = 10;
  pkt.session_id = 1;
  pkt.target_pitch_rad = 0.5f;
  pkt.target_yaw_rad = 1.0f;
  EXPECT_TRUE(ch.IngestPacket(pkt, now));

  // Replay with same or lower sequence in same session must be rejected.
  EXPECT_TRUE(!ch.IngestPacket(pkt, now + 1'000'000LL));
  pkt.sequence = 9;
  EXPECT_TRUE(!ch.IngestPacket(pkt, now + 2'000'000LL));

  // Move for 5 ticks while fresh.
  HeadStepOutput last{};
  for (int i = 0; i < 5; ++i) {
    now += 20'000'000LL;
    pkt.sequence = 11 + static_cast<uint64_t>(i);
    EXPECT_TRUE(ch.IngestPacket(pkt, now));
    last = ch.Step(0.0, 0.0, 0.02, now);
    EXPECT_TRUE(last.state == HeadChannelState::kTracking);
  }
  EXPECT_TRUE(last.velocity_yaw_rad_s > 0.1);

  // Stop sending packets -> after >150 ms watchdog trips and brakes to rest.
  now += 160'000'000LL;
  last = ch.Step(0.0, 0.0, 0.02, now);
  EXPECT_TRUE(last.state == HeadChannelState::kHoldStale);
  EXPECT_TRUE(last.watchdog_trips == 1U);
  EXPECT_TRUE(last.override_active);

  for (int i = 0; i < 30; ++i) {
    now += 20'000'000LL;
    last = ch.Step(0.0, 0.0, 0.02, now);
  }
  EXPECT_NEAR(last.velocity_pitch_rad_s, 0.0, 1e-9);
  EXPECT_NEAR(last.velocity_yaw_rad_s, 0.0, 1e-9);

  // New session + kRecenter must smoothly return to (0, 0).
  HeadTargetPacket rec;
  rec.mode = HeadCommandMode::kRecenter;
  rec.sequence = 1;
  rec.session_id = 2;
  for (int i = 0; i < 120; ++i) {
    now += 20'000'000LL;
    rec.sequence = static_cast<uint64_t>(i + 1);
    EXPECT_TRUE(ch.IngestPacket(rec, now));
    last = ch.Step(0.0, 0.0, 0.02, now);
    EXPECT_TRUE(last.state == HeadChannelState::kRecentering);
    EXPECT_TRUE(std::abs(last.velocity_yaw_rad_s) <=
                kH2RecenterMaxSpeedRadS + 1e-9);
  }
  EXPECT_NEAR(last.command_pitch_rad, 0.0, 1e-4);
  EXPECT_NEAR(last.command_yaw_rad, 0.0, 1e-4);

  // Release mode deactivates override cleanly.
  now += 20'000'000LL;
  HeadTargetPacket rel;
  rel.mode = HeadCommandMode::kRelease;
  rel.sequence = 200;
  rel.session_id = 2;
  EXPECT_TRUE(ch.IngestPacket(rel, now));
  last = ch.Step(0.12, -0.34, 0.02, now);
  EXPECT_TRUE(last.state == HeadChannelState::kReleased);
  EXPECT_TRUE(!last.override_active);
}

void TestLoopbackUdpRoundTrip() {
  using namespace xvi_teleop;

  HeadChannelConfig cfg;
  cfg.udp_port = 0;  // Ephemeral port
  cfg.send_telemetry_reply = true;
  HeadTargetChannel ch(cfg);
  EXPECT_TRUE(ch.Open());
  EXPECT_TRUE(ch.bound_port() > 0);

  const int client_fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  EXPECT_TRUE(client_fd >= 0);

  sockaddr_in client_addr{};
  client_addr.sin_family = AF_INET;
  client_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  client_addr.sin_port = 0;
  EXPECT_TRUE(::bind(client_fd, reinterpret_cast<const sockaddr*>(&client_addr),
                     sizeof(client_addr)) == 0);

  sockaddr_in server_addr{};
  server_addr.sin_family = AF_INET;
  server_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  server_addr.sin_port = htons(ch.bound_port());

  // Send one garbage packet + one valid tracking packet.
  const uint8_t garbage[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  (void)::sendto(client_fd, garbage, sizeof(garbage), 0,
                 reinterpret_cast<const sockaddr*>(&server_addr),
                 sizeof(server_addr));

  HeadTargetPacket pkt;
  pkt.mode = HeadCommandMode::kTrack;
  pkt.sequence = 1;
  pkt.session_id = 9001;
  pkt.target_pitch_rad = 0.2f;
  pkt.target_yaw_rad = -0.3f;
  const auto encoded = EncodeHeadTargetPacket(pkt);
  const ssize_t sent = ::sendto(
      client_fd, encoded.data(), encoded.size(), 0,
      reinterpret_cast<const sockaddr*>(&server_addr), sizeof(server_addr));
  EXPECT_TRUE(sent == static_cast<ssize_t>(kHeadCmdPacketBytes));

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const auto out = ch.Step(0.05, -0.05, 0.02, MonotonicNowNs());
  EXPECT_TRUE(out.state == HeadChannelState::kTracking);
  EXPECT_TRUE(out.rx_valid_count == 1U);
  EXPECT_TRUE(out.rx_rejected_count == 1U);
  EXPECT_TRUE(out.command_pitch_rad > 0.05);
  EXPECT_TRUE(out.command_yaw_rad < -0.05);

  // Verify loopback telemetry reply arrived.
  timeval tv{};
  tv.tv_sec = 0;
  tv.tv_usec = 200'000;
  (void)::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  std::array<uint8_t, 128> reply_buf{};
  const ssize_t n = ::recv(client_fd, reply_buf.data(), reply_buf.size(), 0);
  EXPECT_TRUE(n == static_cast<ssize_t>(kHeadTelemetryPacketBytes));
  const auto tel = DecodeHeadTelemetryPacket(reply_buf.data(),
                                             static_cast<std::size_t>(n));
  EXPECT_TRUE(tel.has_value());
  if (tel.has_value()) {
    EXPECT_TRUE(tel->state == HeadChannelState::kTracking);
    EXPECT_TRUE(tel->active_sequence == 1U);
    EXPECT_TRUE(tel->rx_valid_count == 1U);
    EXPECT_TRUE(tel->rx_rejected_count == 1U);
    EXPECT_NEAR(tel->measured_pitch_rad, 0.05f, 1e-5f);
    EXPECT_NEAR(tel->command_pitch_rad, static_cast<float>(out.command_pitch_rad),
                1e-5f);
  }
  ::close(client_fd);
}

}  // namespace

int main() {
  TestPacketCodecAndValidation();
  TestBumplessAndUrdfHardClamping();
  TestWatchdogAndRecenterAndReplayRejection();
  TestLoopbackUdpRoundTrip();
  if (g_failures > 0) {
    std::cerr << g_failures << " test assertion(s) failed." << std::endl;
    return 1;
  }
  std::cout << "ALL HeadTargetChannel C++20 tests PASSED." << std::endl;
  return 0;
}
