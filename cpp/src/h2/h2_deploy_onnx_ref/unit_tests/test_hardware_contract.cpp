#include "h2_joint_mapping.hpp"
#include "error_monitor.hpp"
#include "policy_parameters.hpp"
#include <string>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>

namespace {
bool Close(double lhs, double rhs, double tolerance = 1e-9) {
  return std::abs(lhs - rhs) <= tolerance;
}
}  // namespace

int main() {
  constexpr std::array<std::size_t, H2_NUM_MOTOR> expected_policy_to_sdk = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
      29, 30,
      15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28};
  if (h2_joint_mapping::kPolicyToSdkMotor != expected_policy_to_sdk) return 1;
  for (std::size_t pol = 0; pol < H2_NUM_MOTOR; ++pol) {
    const std::size_t sdk = h2_joint_mapping::kPolicyToSdkMotor[pol];
    if (h2_joint_mapping::kSdkToPolicyMotor[sdk] != pol) return 2;
  }
  if (static_cast<int>(Mode::PR) != 0) return 3;

  constexpr std::array<int, H2_NUM_MOTOR> expected_isaaclab_to_policy = {
      0, 3, 6, 9, 14, 19, 1, 4, 7, 10, 15, 20, 2, 5, 8, 11,
      16, 12, 17, 21, 23, 25, 27, 29, 13, 18, 22, 24, 26, 28, 30};
  if (isaaclab_to_mujoco != expected_isaaclab_to_policy) return 4;
  for (std::size_t pol = 0; pol < H2_NUM_MOTOR; ++pol) {
    const int policy = isaaclab_to_mujoco[pol];
    if (mujoco_to_isaaclab[static_cast<std::size_t>(policy)] !=
        static_cast<int>(pol)) return 5;
  }

  const bool is_h2_wbc_v1 = h2wbc_ankle_control_profile() == "h2_wbc_v1";
  const double exp_ar = is_h2_wbc_v1 ? (0.25 * 17.7 / 60.0) : (0.25 * 19.0 / 60.0);
  const double exp_ap = is_h2_wbc_v1 ? (0.25 * 105.6 / 90.0) : (0.25 * 66.0 / 90.0);
  const std::array<double, H2_NUM_MOTOR> expected_scale = {
      0.45, 0.45, 0.45, 0.45, exp_ar, exp_ap,
      0.45, 0.45, 0.45, 0.45, exp_ar, exp_ap,
      0.2, 0.2, 0.2, 0.0, 0.0,
      0.3375, 0.3375, 0.3375, 0.3375, 0.3375, 0.3125, 0.3125,
      0.3375, 0.3375, 0.3375, 0.3375, 0.3375, 0.3125, 0.3125};
  constexpr std::array<double, H2_NUM_MOTOR> expected_kp = {
      200, 200, 200, 200, 60, 90, 200, 200, 200, 200, 60, 90,
      150, 150, 150, 40, 40,
      40, 40, 40, 40, 40, 20, 20, 40, 40, 40, 40, 40, 20, 20};
  constexpr std::array<double, H2_NUM_MOTOR> expected_kd = {
      4, 4, 4, 4, 0.525, 2.18, 4, 4, 4, 4, 0.525, 2.18,
      3, 3, 3, 2, 2,
      2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 1, 1};
  for (std::size_t pol = 0; pol < H2_NUM_MOTOR; ++pol) {
    if (!Close(h2wbc_action_scale_for_motor(pol), expected_scale[pol])) return 6;
    if (!Close(h2wbc_kp_for_motor(pol), expected_kp[pol], 1e-6)) return 7;
    if (!Close(h2wbc_kd_for_motor(pol), expected_kd[pol], 1e-6)) return 8;
  }
  if (H2_HEAD_PITCH_POLICY_INDEX != 11 || H2_HEAD_YAW_POLICY_INDEX != 16) return 9;

  // Simulate the real command writer: unique policy-order values must land at
  // the exact SDK index and recover losslessly through the inverse mapping.
  std::array<double, H2_NUM_MOTOR> planner_command{};
  std::array<double, H2_NUM_MOTOR> sdk_command{};
  for (std::size_t pol = 0; pol < H2_NUM_MOTOR; ++pol) {
    planner_command[pol] = 1000.0 + static_cast<double>(pol);
    sdk_command[h2_joint_mapping::kPolicyToSdkMotor[pol]] = planner_command[pol];
  }
  for (std::size_t sdk = 0; sdk < H2_NUM_MOTOR; ++sdk) {
    const std::size_t pol = h2_joint_mapping::kSdkToPolicyMotor[sdk];
    if (sdk_command[sdk] != planner_command[pol]) return 10;
  }
  // Verify canonical 31-joint H2 name table (#51: ankle roll before pitch, neck at 15/16, no OOB).
  if (h2_joint_mapping::kH2JointNamesHw.size() != 31) return 14;
  for (std::size_t i = 0; i < H2_NUM_MOTOR; ++i) {
    if (h2_joint_mapping::kH2JointNamesHw[i] == nullptr ||
        h2_joint_mapping::kH2JointNamesHw[i][0] == '\0') {
      return 15;
    }
  }
  if (std::string(h2_joint_mapping::kH2JointNamesHw[4]) != "Left Ankle Roll" ||
      std::string(h2_joint_mapping::kH2JointNamesHw[5]) != "Left Ankle Pitch" ||
      std::string(h2_joint_mapping::kH2JointNamesHw[10]) != "Right Ankle Roll" ||
      std::string(h2_joint_mapping::kH2JointNamesHw[11]) != "Right Ankle Pitch" ||
      std::string(h2_joint_mapping::kH2JointNamesHw[15]) != "Neck Pitch" ||
      std::string(h2_joint_mapping::kH2JointNamesHw[16]) != "Neck Yaw" ||
      std::string(h2_joint_mapping::kH2JointNamesHw[17]) != "Left Shoulder Pitch" ||
      std::string(h2_joint_mapping::kH2JointNamesHw[30]) != "Right Wrist Yaw") {
    return 16;
  }

  // Verify 31-joint H2 ErrorMonitor covers neck (15/16) and right wrist (30) with spoken summary.
  ErrorMonitor monitor;
  std::array<uint32_t, H2_NUM_MOTOR> faults{};
  faults[4] = 0x0007;   // LeftAnkleRoll
  faults[15] = 0x0010;  // HeadPitch / Neck Pitch
  faults[30] = 0x0020;  // RightWristYaw
  monitor.update(faults);
  if (!monitor.hasErrors() || monitor.getErrorCount() != 3) return 11;
  const std::string summary = monitor.faultSummary();
  if (summary.find("Left Ankle Roll") == std::string::npos ||
      summary.find("Neck Pitch") == std::string::npos ||
      summary.find("Right Wrist Yaw") == std::string::npos) {
    return 12;
  }
  faults.fill(0);
  monitor.update(faults);
  if (monitor.hasErrors() || !monitor.faultSummary().empty()) return 13;
  // #53: Verify -fno-finite-math-only preserves runtime NaN/Inf rejection in std::isfinite/std::isnan.
  volatile float v_nan = std::numeric_limits<float>::quiet_NaN();
  volatile float v_inf = std::numeric_limits<float>::infinity();
  volatile float v_ninf = -std::numeric_limits<float>::infinity();
  volatile double d_nan = std::numeric_limits<double>::quiet_NaN();
  volatile double d_inf = std::numeric_limits<double>::infinity();
  const float f_nan = v_nan;
  const float f_inf = v_inf;
  const float f_ninf = v_ninf;
  if (std::isfinite(f_nan) || !std::isnan(f_nan)) return 17;
  if (std::isfinite(f_inf) || std::isfinite(f_ninf)) return 18;
  if (std::isfinite(static_cast<double>(d_nan)) || !std::isnan(static_cast<double>(d_nan))) return 19;
  if (std::isfinite(static_cast<double>(d_inf))) return 20;
  std::array<float, 4> buf = {0.0f, 1.0f, f_nan, -1.0f};
  bool all_finite = true;
  for (float x : buf) {
    if (!std::isfinite(x)) {
      all_finite = false;
      break;
    }
  }
  if (all_finite) return 21;
  return 0;
}
