// Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
/**
 * @file error_monitor.hpp
 * @brief Monitors motor error states from LowState and prints warnings on
 *        state transitions, with periodic reminders for persistent faults.
 *
 * The Unitree H2 robot reports per-motor fault codes across all 31 joints via the `motorstate()` field in
 * each MotorState_ message (part of LowState_ on topic `rt/lowstate`).  A
 * non-zero value indicates a motor fault.
 *
 * ErrorMonitor tracks the previous motorstate value for each motor and:
 *  1. Prints immediately on state transitions (fault appears / clears / changes).
 *  2. Prints a periodic summary while any faults persist, so the message
 *     is not lost in other log output.
 *
 * Called at 500 Hz from LowStateHandler.  The reminder interval defaults to
 * every 2500 calls (~5 seconds).
 */

#pragma once

#include <array>
#include <cstdint>
#include <iostream>
#include <string>

#include "h2_joint_mapping.hpp"
#include "robot_parameters.hpp"

/**
 * @class ErrorMonitor
 * @brief Detects motor fault transitions and periodically reminds about
 *        persistent faults.
 *
 * Usage: call `update()` with the current motor error codes from each
 * LowState callback.
 */
class ErrorMonitor {
 public:
  /**
   * @param reminder_interval  Number of update() calls between periodic
   *        reminders while faults persist.  At 500 Hz, 2500 = every ~5 s.
   */
  explicit ErrorMonitor(int reminder_interval = 500)
    : reminder_interval_(reminder_interval) {
    prev_motorstate_.fill(0);
  }

  /**
   * @brief Check motor error states, print on transitions and periodic reminders.
   * @param motorstates Array of motorstate error codes, one per motor.
   */
  void update(const std::array<uint32_t, H2_NUM_MOTOR>& motorstates) {
    for (int i = 0; i < H2_NUM_MOTOR; ++i) {
      uint32_t state = motorstates[i];
      if (state != prev_motorstate_[i]) {
        if (state != 0 && prev_motorstate_[i] == 0) {
          // New fault
          std::cout << "[ErrorMonitor] Motor " << i << " (" << jointName(i)
                    << ") FAULT: code 0x" << std::hex << state << std::dec
                    << std::endl;
          error_count_++;
        } else if (state == 0 && prev_motorstate_[i] != 0) {
          // Fault cleared
          std::cout << "[ErrorMonitor] Motor " << i << " (" << jointName(i)
                    << ") fault CLEARED" << std::endl;
          if (error_count_ > 0) error_count_--;
        } else {
          // Fault code changed
          std::cout << "[ErrorMonitor] Motor " << i << " (" << jointName(i)
                    << ") fault CHANGED: 0x" << std::hex << prev_motorstate_[i]
                    << " -> 0x" << state << std::dec << std::endl;
        }
        prev_motorstate_[i] = state;
        reminder_counter_ = 0;  // reset reminder timer on any transition
      }
    }

    // Periodic reminder while faults persist
    if (error_count_ > 0) {
      reminder_counter_++;
      if (reminder_counter_ >= reminder_interval_) {
        reminder_counter_ = 0;
        std::cout << "[ErrorMonitor] " << error_count_
                  << " motor(s) still faulted:";
        for (int i = 0; i < H2_NUM_MOTOR; ++i) {
          if (prev_motorstate_[i] != 0) {
            std::cout << " " << jointName(i) << "(0x" << std::hex
                      << prev_motorstate_[i] << std::dec << ")";
          }
        }
        std::cout << std::endl;
      }
    }
  }

  /// Number of motors currently in a faulted state.
  int getErrorCount() const { return error_count_; }

  /// True if any motor is currently faulted.
  bool hasErrors() const { return error_count_ > 0; }

  /// Spoken alert summary listing all currently faulted H2 joints (31-DoF policy/hardware order).
  std::string faultSummary() const {
    if (error_count_ <= 0) return "";
    std::string msg = "Warning! Motor error at ";
    bool first = true;
    for (int i = 0; i < H2_NUM_MOTOR; ++i) {
      if (prev_motorstate_[i] != 0) {
        if (!first) msg += ", ";
        msg += spokenJointName(i);
        first = false;
      }
    }
    return first ? "" : msg;
  }

  static const char* spokenJointName(int index) {
    if (index >= 0 && index < H2_NUM_MOTOR) {
      return h2_joint_mapping::kH2JointNamesHw[static_cast<std::size_t>(index)];
    }
    return "Unknown Joint";
  }

 private:
  std::array<uint32_t, H2_NUM_MOTOR> prev_motorstate_;
  int error_count_ = 0;
  int reminder_interval_ = 2500;
  int reminder_counter_ = 0;

  static const char* jointName(int index) {
    static const char* names[] = {
      "LeftHipPitch",       // 0
      "LeftHipRoll",        // 1
      "LeftHipYaw",         // 2
      "LeftKnee",           // 3
      "LeftAnkleRoll",      // 4
      "LeftAnklePitch",     // 5
      "RightHipPitch",      // 6
      "RightHipRoll",       // 7
      "RightHipYaw",        // 8
      "RightKnee",          // 9
      "RightAnkleRoll",     // 10
      "RightAnklePitch",    // 11
      "WaistYaw",           // 12
      "WaistRoll",          // 13
      "WaistPitch",         // 14
      "HeadPitch",          // 15
      "HeadYaw",            // 16
      "LeftShoulderPitch",  // 17
      "LeftShoulderRoll",   // 18
      "LeftShoulderYaw",    // 19
      "LeftElbow",          // 20
      "LeftWristRoll",      // 21
      "LeftWristPitch",     // 22
      "LeftWristYaw",       // 23
      "RightShoulderPitch", // 24
      "RightShoulderRoll",  // 25
      "RightShoulderYaw",   // 26
      "RightElbow",         // 27
      "RightWristRoll",     // 28
      "RightWristPitch",    // 29
      "RightWristYaw",      // 30
    };
    static_assert(sizeof(names) / sizeof(names[0]) == H2_NUM_MOTOR,
                  "ErrorMonitor joint names must match H2_NUM_MOTOR");
    if (index >= 0 && index < H2_NUM_MOTOR) return names[index];
    return "Unknown";
  }
};
