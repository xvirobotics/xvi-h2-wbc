// Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
#ifndef POLICY_PARAMETERS_HPP
#define POLICY_PARAMETERS_HPP

#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include "robot_parameters.hpp"

const double ONE_DEGREE = 0.0174533;

const std::array<int, 5> vr_5point_index = {30, 31, 0, 20, 21};
const std::array<int, 3> vr_3point_index = {30, 31, 9};

const std::vector<int> upper_body_joint_mujoco_order_in_isaaclab_index = {2, 5, 8, 12, 17, 21, 23, 25, 27, 29, 13, 18, 22, 24, 26, 28, 30};
const std::vector<int> upper_body_joint_mujoco_order_in_mujoco_index = {12, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30};
const std::vector<int> upper_body_joint_isaaclab_order_in_isaaclab_index = {2, 5, 8, 12, 13, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30};
const std::vector<int> upper_body_joint_isaaclab_order_in_mujoco_index = {12, 13, 14, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28, 22, 29, 23, 30};

const std::vector<int> wrist_joint_mujoco_order_in_isaaclab_index = {25, 27, 29, 26, 28, 30};
const std::vector<int> wrist_joint_mujoco_order_in_mujoco_index = {21, 22, 23, 28, 29, 30};
const std::vector<int> wrist_joint_isaaclab_order_in_isaaclab_index = {25, 26, 27, 28, 29, 30};
const std::vector<int> wrist_joint_isaaclab_order_in_mujoco_index = {21, 28, 22, 29, 23, 30};

const std::vector<int> lower_body_joint_mujoco_order_in_isaaclab_index = {0, 3, 6, 9, 14, 19, 1, 4, 7, 10, 15, 20};
const std::vector<int> lower_body_joint_mujoco_order_in_mujoco_index = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
const std::vector<int> lower_body_joint_isaaclab_order_in_isaaclab_index = {0, 1, 3, 4, 6, 7, 9, 10, 14, 15, 19, 20};
const std::vector<int> lower_body_joint_isaaclab_order_in_mujoco_index = {0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11};

const std::array<int, H2_NUM_MOTOR> isaaclab_to_mujoco = {
    0, 3, 6, 9, 14, 19, 1, 4,
    7, 10, 15, 20, 2, 5, 8, 11,
    16, 12, 17, 21, 23, 25, 27, 29,
    13, 18, 22, 24, 26, 28, 30
};
const std::array<int, H2_NUM_MOTOR> mujoco_to_isaaclab = {
    0, 6, 12, 1, 7, 13, 2, 8,
    14, 3, 9, 15, 17, 24, 4, 10,
    16, 18, 25, 5, 11, 19, 26, 20,
    27, 21, 28, 22, 29, 23, 30
};

constexpr int H2_HEAD_PITCH_POLICY_INDEX = 11;
constexpr int H2_HEAD_YAW_POLICY_INDEX = 16;

const std::array<double, H2_NUM_MOTOR> h2_action_scale = {
    0.45, 0.45, 0.45, 0.45, 0.11875, 0.4125, 0.45, 0.45,
    0.45, 0.45, 0.11875, 0.4125, 0.2, 0.2, 0.2, 0,
    0, 0.3375, 0.3375, 0.3375, 0.3375, 0.3375, 0.3125, 0.3125,
    0.3375, 0.3375, 0.3375, 0.3375, 0.3375, 0.3125, 0.3125
};

// H2 WBC v1 ankle action scales (roll=0.07375, pitch=0.293333...).
const std::array<double, H2_NUM_MOTOR> h2_action_scale_wbc_v1 = [] {
    auto scale = h2_action_scale;
    scale[LeftAnkleRoll] = 0.25 * 17.7 / 60.0;
    scale[RightAnkleRoll] = 0.25 * 17.7 / 60.0;
    scale[LeftAnklePitch] = 0.25 * 105.6 / 90.0;
    scale[RightAnklePitch] = 0.25 * 105.6 / 90.0;
    return scale;
}();

// H2 WBC 29-joint policy order in H2 MuJoCo / hardware index space (skips HeadPitch=15, HeadYaw=16).
constexpr std::array<int, 29> H2_WBC_POLICY_IDX_IN_MUJOCO = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
};

inline double h2wbc_env_double_or(const char* name, double default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return default_value;
    }
    try {
        return std::stod(value);
    } catch (...) {
        return default_value;
    }
}

inline double h2wbc_positive_env_double_or(const char* name, double default_value) {
    const char* raw = std::getenv(name);
    double value = default_value;
    if (raw != nullptr && *raw != '\0') {
        try {
            size_t parsed = 0;
            value = std::stod(raw, &parsed);
            if (raw[parsed] != '\0') {
                throw std::runtime_error("trailing characters");
            }
        } catch (...) {
            throw std::runtime_error(std::string(name) + " must be a valid floating-point value");
        }
    }
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::runtime_error(std::string(name) + " must be finite and positive");
    }
    return value;
}

inline std::string h2wbc_ankle_control_profile() {
    const char* value = std::getenv("H2WBC_ANKLE_CONTROL_PROFILE");
    return value == nullptr || *value == '\0' ? std::string("release") : std::string(value);
}

inline bool h2wbc_is_ankle_roll(size_t motor_index) {
    return motor_index == LeftAnkleRoll || motor_index == RightAnkleRoll;
}

inline bool h2wbc_is_ankle_pitch(size_t motor_index) {
    return motor_index == LeftAnklePitch || motor_index == RightAnklePitch;
}

inline bool h2wbc_unitree_ankle_profile() {
    static const std::string profile = h2wbc_ankle_control_profile();
    return profile == "h2_wbc_v1";
}

inline double h2wbc_ankle_roll_kd_mult() {
    static const double common = h2wbc_positive_env_double_or("H2WBC_ANKLE_KD_MULT", 1.0);
    static const double value = h2wbc_positive_env_double_or(
        "H2WBC_ANKLE_ROLL_KD_MULT", common);
    return value;
}

inline double h2wbc_ankle_pitch_kd_mult() {
    static const double common = h2wbc_positive_env_double_or("H2WBC_ANKLE_KD_MULT", 1.0);
    static const double value = h2wbc_positive_env_double_or(
        "H2WBC_ANKLE_PITCH_KD_MULT", common);
    return value;
}

inline double h2wbc_action_scale_mult() {
    static const double value = h2wbc_env_double_or("H2WBC_ACTION_SCALE_MULT", 1.0);
    return value;
}

inline std::string h2wbc_action_scale_profile() {
    const char* value = std::getenv("H2WBC_ACTION_SCALE_PROFILE");
    return value == nullptr || *value == '\0' ? std::string("current") : std::string(value);
}

inline bool h2wbc_reference_pd_profile() {
    static const std::string profile = h2wbc_action_scale_profile();
    return profile == "h2_reference_pd";
}

inline double h2wbc_action_scale_for_motor(size_t motor_index) {
    if (h2wbc_unitree_ankle_profile() &&
        (h2wbc_is_ankle_roll(motor_index) || h2wbc_is_ankle_pitch(motor_index))) {
        return h2_action_scale_wbc_v1.at(motor_index);
    }
    return h2_action_scale.at(motor_index);
}

const std::array<float, H2_NUM_MOTOR> kps = {
    200.0f, 200.0f, 200.0f, 200.0f, 40.0f, 40.0f, 200.0f, 200.0f,
    200.0f, 200.0f, 40.0f, 40.0f, 150.0f, 150.0f, 150.0f, 40.0f,
    40.0f, 40.0f, 40.0f, 40.0f, 40.0f, 40.0f, 20.0f, 20.0f,
    40.0f, 40.0f, 40.0f, 40.0f, 40.0f, 20.0f, 20.0f
};

const std::array<float, H2_NUM_MOTOR> kds = {
    4.0f, 4.0f, 4.0f, 4.0f, 2.0f, 2.0f, 4.0f, 4.0f,
    4.0f, 4.0f, 2.0f, 2.0f, 3.0f, 3.0f, 3.0f, 2.0f,
    2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 1.0f, 1.0f,
    2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 1.0f, 1.0f
};

inline std::string h2wbc_pd_profile() {
    const char* value = std::getenv("H2WBC_PD_PROFILE");
    return value == nullptr || *value == '\0' ? std::string("current") : std::string(value);
}

inline float h2wbc_kp_for_motor(size_t motor_index) {
    static const std::string profile = h2wbc_pd_profile();
    if (profile == "h2_reference_pd" &&
        (motor_index == HeadPitch || motor_index == HeadYaw)) {
        return static_cast<float>(
            30.0 * h2wbc_env_double_or("H2WBC_HEAD_PD_STIFFNESS_SCALE", 1.0));
    }
    if (h2wbc_unitree_ankle_profile()) {
        if (h2wbc_is_ankle_roll(motor_index)) {
            return 60.0f;
        }
        if (h2wbc_is_ankle_pitch(motor_index)) {
            return 90.0f;
        }
    }
    return kps.at(motor_index);
}

inline float h2wbc_kd_for_motor(size_t motor_index) {
    static const std::string profile = h2wbc_pd_profile();
    if (profile == "h2_reference_pd" &&
        (motor_index == HeadPitch || motor_index == HeadYaw)) {
        return static_cast<float>(
            1.0 * h2wbc_env_double_or("H2WBC_HEAD_PD_DAMPING_SCALE", 1.0));
    }
    if (h2wbc_unitree_ankle_profile()) {
        if (h2wbc_is_ankle_roll(motor_index)) {
            return static_cast<float>(0.3 * h2wbc_ankle_roll_kd_mult());
        }
        if (h2wbc_is_ankle_pitch(motor_index)) {
            return static_cast<float>(0.1 * h2wbc_ankle_pitch_kd_mult());
        }
    }
    return kds.at(motor_index);
}

const std::array<double, H2_NUM_MOTOR> default_angles = {
    -0.312, 0, 0, 0.669, 0, -0.363, -0.312, 0,
    0, 0.669, 0, -0.363, 0, 0, 0, 0,
    0, 0.2, 0.2, 0, 0.6, 0, 0, 0,
    0.2, -0.2, 0, 0.6, 0, 0, 0
};

const std::array<double, H2_NUM_MOTOR> lower_limits = {
    -2.4526, -0.467441, -2.827, -0.08725, -0.349066, -1.13446,
    -2.4526, -2.16886, -2.827, -0.08725, -0.296706, -1.13446,
    -1.7453, -0.5236, -0.43633, -0.5236, -1.7453, -2.61799,
    -0.516617, -2.61799, -0.986111, -2.61799, -0.436332, -1.22173,
    -2.61799, -2.63545, -2.61799, -0.986111, -2.61799, -0.436332,
    -1.22173
};

const std::array<double, H2_NUM_MOTOR> upper_limits = {
    2.77542, 2.16886, 2.827, 2.53025, 0.296706, 0.610865,
    2.77542, 0.467441, 2.827, 2.53025, 0.349066, 0.610865,
    1.7453, 0.5236, 0.5236, 0.83775, 1.7453, 1.8326,
    2.63545, 2.61799, 3.07178, 2.61799, 0.436332, 1.22173,
    1.8326, 0.516617, 2.61799, 3.07178, 2.61799, 0.436332,
    1.22173
};

#endif // POLICY_PARAMETERS_HPP
