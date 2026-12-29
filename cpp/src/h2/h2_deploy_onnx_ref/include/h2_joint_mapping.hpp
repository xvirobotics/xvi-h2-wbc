#ifndef H2_JOINT_MAPPING_HPP
#define H2_JOINT_MAPPING_HPP

#include <array>
#include <cstddef>

#include "robot_parameters.hpp"

namespace h2_joint_mapping {

// H2 WBC uses the MuJoCo/deploy order with head at 15/16. Unitree SDK2
// exposes the physical low-level order with arms at 15..28 and neck at 29/30.
inline constexpr std::array<std::size_t, H2_NUM_MOTOR> kPolicyToSdkMotor = {
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11,
    12, 13, 14,
    29, 30,
    15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 26, 27, 28,
};

inline constexpr std::array<std::size_t, H2_NUM_MOTOR> kSdkToPolicyMotor = {
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11,
    12, 13, 14,
    17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30,
    15, 16,
};

constexpr bool IsPermutation(const std::array<std::size_t, H2_NUM_MOTOR>& mapping) {
  std::array<bool, H2_NUM_MOTOR> seen{};
  for (const std::size_t index : mapping) {
    if (index >= H2_NUM_MOTOR || seen[index]) {
      return false;
    }
    seen[index] = true;
  }
  return true;
}

constexpr bool AreInverseMappings() {
  for (std::size_t policy_index = 0; policy_index < H2_NUM_MOTOR; ++policy_index) {
    const std::size_t sdk_index = kPolicyToSdkMotor[policy_index];
    if (kSdkToPolicyMotor[sdk_index] != policy_index) {
      return false;
    }
  }
  return true;
}

static_assert(IsPermutation(kPolicyToSdkMotor));
static_assert(IsPermutation(kSdkToPolicyMotor));
static_assert(AreInverseMappings());

// Canonical human-readable names for all 31 Unitree H2 motors in hardware/policy
// order (0..5 left leg, 6..11 right leg, 12..14 waist, 15..16 neck, 17..23 left
// arm, 24..30 right arm). Shared across high-temp warnings, manual temperature
// query (H/F key), and ErrorMonitor spoken fault summaries.
inline constexpr std::array<const char*, H2_NUM_MOTOR> kH2JointNamesHw = {
    "Left Hip Pitch", "Left Hip Roll", "Left Hip Yaw", "Left Knee",
    "Left Ankle Roll", "Left Ankle Pitch",
    "Right Hip Pitch", "Right Hip Roll", "Right Hip Yaw", "Right Knee",
    "Right Ankle Roll", "Right Ankle Pitch",
    "Waist Yaw", "Waist Roll", "Waist Pitch",
    "Neck Pitch", "Neck Yaw",
    "Left Shoulder Pitch", "Left Shoulder Roll", "Left Shoulder Yaw", "Left Elbow",
    "Left Wrist Roll", "Left Wrist Pitch", "Left Wrist Yaw",
    "Right Shoulder Pitch", "Right Shoulder Roll", "Right Shoulder Yaw", "Right Elbow",
    "Right Wrist Roll", "Right Wrist Pitch", "Right Wrist Yaw",
};
static_assert(kH2JointNamesHw.size() == H2_NUM_MOTOR);

}  // namespace h2_joint_mapping

#endif  // H2_JOINT_MAPPING_HPP
