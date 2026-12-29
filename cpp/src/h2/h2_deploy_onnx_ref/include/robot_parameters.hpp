// Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
#ifndef ROBOT_PARAMETERS_HPP
#define ROBOT_PARAMETERS_HPP

#include <atomic>

#include <array>
#include <cstdint>
#include <string>

static const std::string HG_CMD_TOPIC = "rt/lowcmd";
static const std::string HG_IMU_TORSO = "rt/secondary_imu";
static const std::string HG_STATE_TOPIC = "rt/lowstate";

const int H2_NUM_MOTOR = 31;

struct MotorCommand {
    uint32_t sequence = 0;
    std::array<float, H2_NUM_MOTOR> q_target = {};
    std::array<float, H2_NUM_MOTOR> dq_target = {};
    std::array<float, H2_NUM_MOTOR> kp = {};
    std::array<float, H2_NUM_MOTOR> kd = {};
    std::array<float, H2_NUM_MOTOR> tau_ff = {};
};

struct HeadingState {
    std::array<double, 4> init_base_quat;
    double delta_heading;
    HeadingState(const std::array<double, 4>& quat = {1.0, 0.0, 0.0, 0.0}, double delta = 0.0)
        : init_base_quat(quat), delta_heading(delta) {}
};

struct OperatorState {
  std::atomic<bool> stop{false};
  bool start = false;
  bool play = false;
};

enum class Mode {
  PR = 0,
  AB = 1
};

enum H2JointIndex {
  LeftHipPitch = 0,
  LeftHipRoll = 1,
  LeftHipYaw = 2,
  LeftKnee = 3,
  LeftAnkleRoll = 4,
  LeftAnklePitch = 5,
  RightHipPitch = 6,
  RightHipRoll = 7,
  RightHipYaw = 8,
  RightKnee = 9,
  RightAnkleRoll = 10,
  RightAnklePitch = 11,
  WaistYaw = 12,
  WaistRoll = 13,
  WaistPitch = 14,
  HeadPitch = 15,
  HeadYaw = 16,
  LeftShoulderPitch = 17,
  LeftShoulderRoll = 18,
  LeftShoulderYaw = 19,
  LeftElbow = 20,
  LeftWristRoll = 21,
  LeftWristPitch = 22,
  LeftWristYaw = 23,
  RightShoulderPitch = 24,
  RightShoulderRoll = 25,
  RightShoulderYaw = 26,
  RightElbow = 27,
  RightWristRoll = 28,
  RightWristPitch = 29,
  RightWristYaw = 30
};

#endif // ROBOT_PARAMETERS_HPP
