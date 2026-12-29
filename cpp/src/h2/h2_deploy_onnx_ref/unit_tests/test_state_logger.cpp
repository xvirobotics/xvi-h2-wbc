#include "state_logger.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <variant>
#include <vector>

int main() {
  const char* root_env = std::getenv("H2WBC_LOG_TEST_DIR");
  if (root_env == nullptr) return 2;
  const std::filesystem::path root(root_env);
  const std::string names =
      "joint_00,joint_01,joint_02,joint_03,joint_04,joint_05,joint_06,joint_07,"
      "joint_08,joint_09,joint_10,joint_11,joint_12,joint_13,joint_14,joint_15,"
      "joint_16,joint_17,joint_18,joint_19,joint_20,joint_21,joint_22,joint_23,"
      "joint_24,joint_25,joint_26,joint_27,joint_28,joint_29,joint_30";
  const std::string identity =
      "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30";
  const std::string zeros =
      "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0";
  std::map<std::string, std::variant<std::string, int, double, bool>> config = {
      {"logger_schema", std::string("h2wbc_log_v1")},
      {"logger_ref_q_adds_default_angles", true},
      {"robot", std::string("h2")},
      {"harness", std::string("unstated")},
      {"control_frequency", 50.0},
      {"reference_motion_path", std::string("test-motion")},
      {"model_path", std::string("test-model")},
      {"encoder_file", std::string("test-encoder")},
      {"joint_names_hardware", names},
      {"isaaclab_to_hardware", identity},
      {"policy_to_sdk_motor", identity},
      {"default_angles_hardware", zeros},
  };
  StateLogger logger(root.string(), 10000, 31, 31, 0.02, true, config);
  std::array<double, 4> quat{1, 0, 0, 0};
  std::array<double, 3> xyz{0, 0, 0};
  std::vector<double> joints(31, 0.0), temperatures(62, 30.0);
  std::vector<double> hands(7, 0.0), token(4, 0.0);
  std::vector<float> targets(31, 0.25f);
  for (int tick = 0; tick < 2; ++tick) {
    logger.LogFullState(quat, xyz, xyz, quat, xyz, xyz, joints, joints, joints,
                        temperatures, joints, joints, hands, hands, hands, hands,
                        hands, hands, tick * 0.02);
    StateLogger::ReferenceTargets reference;
    reference.valid = true;
    reference.frame = tick;
    reference.timesteps = 2;
    reference.ref_q.assign(31, 0.1 * tick);
    reference.ref_root_pos = {double(tick), 0.0, 1.0};
    if (!logger.LogPostState(token, 0, "test_motion", true, reference)) return 3;
    if (!logger.LogSentQTarget(targets)) return 4;
  }
  return 0;
}
