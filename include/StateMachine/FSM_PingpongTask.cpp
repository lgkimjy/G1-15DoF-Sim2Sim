#include "FSM_PingpongTask.hpp"

#include "Controller/Hybrid/decomposed_wbc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace
{
constexpr int kPolicyActionDim = static_cast<int>(g1_reduced_order::num_act_joint);
constexpr double kControlDt = 0.001;
constexpr double kPi = 3.14159265358979323846;
constexpr int kFloatingBaseDof = 6;
constexpr int kUpperBodyFirstJointIndex = 12;
constexpr std::array<int, 12> kLegPolicySlots = {0, 1, 3, 4, 6, 7, 9, 10, 11, 12, 13, 14};
constexpr std::array<int, 12> kLegJointIndices = {0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11};
constexpr std::array<int, 3> kTorsoOrientationSlots = {2, 5, 8};
constexpr std::array<const char*, kPolicyActionDim> kReferenceActionJointNames = {
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "torso_roll_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "torso_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "torso_yaw_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint"};
constexpr std::array<int, kPolicyActionDim> kReferenceActionFullJointIndex = {
    0, 6, -1,
    1, 7, -1,
    2, 8, -1,
    3, 9,
    4, 10,
    5, 11};
constexpr std::array<int, 17> kUpperBodyJointIndices = {
    12, 13, 14,
    15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 26, 27, 28};
constexpr int kUpperBodyDof = static_cast<int>(kUpperBodyJointIndices.size());
const Eigen::Vector3d kFallbackTorsoComLocal(0.046665935, 0.003256103, 0.192284379);
const Eigen::Vector3d kVirtualTorsoOrientationLimit(0.52, 0.52, 2.618);

template <typename Derived>
bool allFinite(const Eigen::MatrixBase<Derived>& value)
{
    return value.array().isFinite().all();
}

Eigen::Vector3d readVec3(const YAML::Node& node, const Eigen::Vector3d& fallback)
{
    if (!node || !node.IsSequence() || node.size() < 3) {
        return fallback;
    }
    return Eigen::Vector3d(node[0].as<double>(), node[1].as<double>(), node[2].as<double>());
}

int readRacketSide(const YAML::Node& node, int fallback)
{
    if (!node) return fallback;
    const std::string side = node.as<std::string>();
    if (side == "left" || side == "Left" || side == "LEFT") {
        return -1;
    }
    if (side == "right" || side == "Right" || side == "RIGHT") {
        return 1;
    }
    return fallback;
}

Eigen::Quaterniond yawOnlyQuaternion(const Eigen::Quaterniond& q_raw)
{
    Eigen::Quaterniond q = q_raw;
    if (q.norm() < 1.0e-9) {
        return Eigen::Quaterniond::Identity();
    }
    q.normalize();
    const Eigen::Matrix3d R = q.toRotationMatrix();
    const double yaw = std::atan2(R(1, 0), R(0, 0));
    return Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
}

Eigen::Vector3d orientationErrorWorld(const Eigen::Quaterniond& q_ref_raw,
                                      const Eigen::Quaterniond& q_meas_raw)
{
    Eigen::Quaterniond q_ref = q_ref_raw;
    Eigen::Quaterniond q_meas = q_meas_raw;
    if (q_ref.norm() < 1.0e-9 || q_meas.norm() < 1.0e-9) {
        return Eigen::Vector3d::Zero();
    }
    q_ref.normalize();
    q_meas.normalize();

    Eigen::Quaterniond q_err = q_ref * q_meas.conjugate();
    if (q_err.w() < 0.0) {
        q_err.coeffs() *= -1.0;
    }
    q_err.normalize();

    Eigen::AngleAxisd aa(q_err);
    return aa.axis() * aa.angle();
}

Eigen::Vector2d limitNorm2(const Eigen::Vector2d& value, double max_norm)
{
    if (max_norm <= 0.0) {
        return Eigen::Vector2d::Zero();
    }
    const double norm = value.norm();
    if (norm <= max_norm || norm <= 1.0e-12) {
        return value;
    }
    return value * (max_norm / norm);
}

Eigen::Vector3d limitNorm3(const Eigen::Vector3d& value, double max_norm)
{
    if (max_norm <= 0.0) {
        return Eigen::Vector3d::Zero();
    }
    const double norm = value.norm();
    if (norm <= max_norm || norm <= 1.0e-12) {
        return value;
    }
    return value * (max_norm / norm);
}

Eigen::Vector3d normalizedOr(const Eigen::Vector3d& value, const Eigen::Vector3d& fallback)
{
    if (value.norm() <= 1.0e-9 || !allFinite(value)) {
        return fallback;
    }
    return value.normalized();
}

Eigen::Vector3d projectToPlane(const Eigen::Vector3d& value,
                               const Eigen::Vector3d& plane_normal,
                               const Eigen::Vector3d& fallback)
{
    const Eigen::Vector3d normal = normalizedOr(plane_normal, Eigen::Vector3d::UnitZ());
    const Eigen::Vector3d projected = value - value.dot(normal) * normal;
    return normalizedOr(projected, fallback);
}
} // namespace

template <typename T>
FSM_PingpongTaskState<T>::FSM_PingpongTaskState(RobotData& robot)
    : robot_data_(&robot)
{
    default_jpos_.setZero();
    ref_action_qpos_addr_.fill(-1);
    std::cout << "[ FSM_PingpongTaskState ] Constructed" << std::endl;
}

template <typename T>
FSM_PingpongTaskState<T>::~FSM_PingpongTaskState()
{
    if (ref_data_) {
        mj_deleteData(ref_data_);
        ref_data_ = nullptr;
    }
    if (ref_model_) {
        mj_deleteModel(ref_model_);
        ref_model_ = nullptr;
    }
}

template <typename T>
void FSM_PingpongTaskState<T>::onEnter()
{
    std::cout << "[ FSM_PingpongTaskState ] OnEnter" << std::endl;

    if (viz_) {
        viz_->clearPrefix("pingpong/");
        viz_->clear();
    }

    const std::string config_file = CMAKE_SOURCE_DIR "/config/fsm_PingpongTask_config.yaml";
    readConfig(config_file);

    upper_body_wbc_ = std::make_unique<DecomposedWBC>(kUpperBodyDof, kUpperBodyDof);
    DecomposedWBC::Weights wbc_weights;
    wbc_weights.task = upper_body_wbc_task_weight_;
    wbc_weights.qddot_ref = upper_body_wbc_qddot_ref_weight_;
    wbc_weights.tau = upper_body_wbc_tau_weight_;
    wbc_weights.regularization = upper_body_wbc_regularization_;
    upper_body_wbc_->setWeights(wbc_weights);

    loop_count_ = 0;
    policy_to_robot_ = robot_data_->policy.policy_to_robot;
    if (policy_to_robot_.empty()) {
        policy_to_robot_.assign(g1_reduced_order::policy_to_joint_idx.begin(),
                                g1_reduced_order::policy_to_joint_idx.end());
    }

    policy_.setIoNames(robot_data_->policy.input_name, robot_data_->policy.output_name);
    policy_.setExpectedDims(
        std::max(1, robot_data_->policy.history_length) * (9 + 3 * kPolicyActionDim),
        kPolicyActionDim);
    policy_.load(resolvePolicyPath(robot_data_->policy.onnx_path, config_file));

    action_dim_ = policy_.isLoaded() ? policy_.outputDim() : kPolicyActionDim;
    frame_obs_dim_ = 9 + 3 * action_dim_;
    policy_obs_dim_ = policy_.isLoaded() ? policy_.inputDim()
                                         : frame_obs_dim_ * std::max(1, robot_data_->policy.history_length);

    raw_action_ = Eigen::VectorXd::Zero(action_dim_);
    clipped_action_ = Eigen::VectorXd::Zero(action_dim_);
    last_good_raw_action_ = Eigen::VectorXd::Zero(action_dim_);
    last_action_obs_ = Eigen::VectorXd::Zero(action_dim_);
    frame_obs_ = Eigen::VectorXd::Zero(frame_obs_dim_);
    obs_ = Eigen::VectorXd::Zero(policy_obs_dim_);
    obs_history_.clear();
    last_virtual_torso_rpy_.setZero();
    upper_body_com_ref_filtered_.setZero();
    upper_body_com_ref_filter_initialized_ = false;
    left_hand_anchor_.setZero();
    right_hand_anchor_.setZero();
    right_racket_anchor_.setZero();
    right_racket_home_com_offset_yaw_.setZero();
    right_racket_tip_axis_home_yaw_ = Eigen::Vector3d::UnitX();
    right_racket_pos_ref_.setZero();
    right_racket_normal_ref_ = Eigen::Vector3d::UnitZ();
    right_racket_tip_axis_ref_ = Eigen::Vector3d::UnitX();
    one_hand_pingpong_prediction_valid_ = false;
    one_hand_pingpong_stroke_active_ = false;
    one_hand_pingpong_stroke_start_time_ = -1.0;
    one_hand_pingpong_last_stroke_time_ = -1.0;
    one_hand_pingpong_contact_ref_.setZero();
    one_hand_pingpong_apex_ref_.setZero();
    left_hand_anchor_initialized_ = false;
    right_hand_anchor_initialized_ = false;
    right_racket_anchor_initialized_ = false;
    right_racket_balance_active_ = false;
    right_racket_task_active_ = false;
    current_ball_pos_.setZero();
    current_ball_vel_.setZero();
    current_ball_valid_ = false;

    initializeKinDynModel();
    initializeReferenceModel();
    updateModel();

    robot_data_->ctrl.jpos_d = default_jpos_;
    robot_data_->ctrl.jvel_d.setZero();
    robot_data_->ctrl.torq_d.setZero();

    if (robot_data_->fbk.left_hand_pos_valid) {
        left_hand_anchor_ = robot_data_->fbk.left_hand_pos;
        left_hand_anchor_initialized_ = true;
    }
    if (robot_data_->fbk.right_hand_pos_valid) {
        right_hand_anchor_ = robot_data_->fbk.right_hand_pos;
        right_hand_anchor_initialized_ = true;
    }

    ball_estimator_.reset(ball_initial_pos_, ball_initial_vel_, 0.0);
    robot_data_->ctrl.pingpong_hold_ball_on_racket = hold_ball_on_enter_;
    robot_data_->ctrl.pingpong_hold_racket_side = hold_ball_racket_side_;
    robot_data_->ctrl.pingpong_ball_hold_clearance = hold_ball_clearance_;
    robot_data_->ctrl.pingpong_ball_release_vel = hold_ball_release_vel_;

    updateObservation();
    updateAction();
    applyPolicyAction(clipped_action_);
    updateUpperBodyReferences();
    updateAppliedActionObservation(clipped_action_);
    this->state_time = 0.0;
}

template <typename T>
void FSM_PingpongTaskState<T>::runNominal()
{
    updateModel();
    updateBallState();
    updateCommand();
    updateVisualization();

    this->state_time += kControlDt;
}

template <typename T>
void FSM_PingpongTaskState<T>::setVisualizer(mujoco::TrajVizUtil* visualizer)
{
    viz_ = visualizer;
}

template <typename T>
void FSM_PingpongTaskState<T>::readConfig(const std::string& config_file)
{
    std::cout << "[ FSM_PingpongTaskState ] readConfig: " << config_file << std::endl;
    const YAML::Node yaml_node = YAML::LoadFile(config_file.c_str());

    try {
        if (const YAML::Node policy = yaml_node["policy"]) {
            if (policy["path"]) robot_data_->policy.onnx_path = policy["path"].as<std::string>();
            if (policy["input_name"]) robot_data_->policy.input_name = policy["input_name"].as<std::string>();
            if (policy["output_name"]) robot_data_->policy.output_name = policy["output_name"].as<std::string>();
            if (policy["action_scale"]) robot_data_->policy.action_scale = policy["action_scale"].as<double>();
            if (policy["action_clip"]) robot_data_->policy.action_clip = policy["action_clip"].as<double>();
            if (policy["obs_base_ang_vel_scale"]) {
                robot_data_->policy.obs_base_ang_vel_scale = policy["obs_base_ang_vel_scale"].as<double>();
            }
            if (policy["obs_joint_vel_scale"]) {
                robot_data_->policy.obs_joint_vel_scale = policy["obs_joint_vel_scale"].as<double>();
            }
            if (policy["policy_decimation"]) robot_data_->policy.policy_decimation = policy["policy_decimation"].as<int>();
            if (policy["history_length"]) robot_data_->policy.history_length = policy["history_length"].as<int>();
            if (policy["debug_print_every"]) debug_print_every_ = policy["debug_print_every"].as<int>();
            robot_data_->policy.policy_to_robot.clear();
            if (policy["policy_to_robot"]) {
                for (const auto& idx : policy["policy_to_robot"]) {
                    robot_data_->policy.policy_to_robot.push_back(idx.as<int>());
                }
            }
        }

        const YAML::Node kp = yaml_node["Kp"];
        const YAML::Node kd = yaml_node["Kd"];
        const YAML::Node tau_limit = yaml_node["tau_limit"];
        YAML::Node default_node = yaml_node["default_jpos"];
        if (!default_node) default_node = yaml_node["target_jpos"];
        for (int i = 0; i < num_act_joint; ++i) {
            if (default_node && i < static_cast<int>(default_node.size())) {
                default_jpos_[i] = default_node[i].as<T>();
            }
            if (kp && i < static_cast<int>(kp.size())) {
                robot_data_->param.Kp[i] = kp[i].as<T>();
            }
            if (kd && i < static_cast<int>(kd.size())) {
                robot_data_->param.Kd[i] = kd[i].as<T>();
            }
            if (tau_limit && i < static_cast<int>(tau_limit.size())) {
                robot_data_->param.tau_limit[i] = tau_limit[i].as<T>();
            }
        }

        if (yaml_node["t_mov"]) t_mov_ = yaml_node["t_mov"].as<T>();

        if (const YAML::Node torso = yaml_node["virtual_torso"]) {
            if (torso["orientation_scale"]) {
                virtual_torso_orientation_scale_ = torso["orientation_scale"].as<double>();
            }
            if (torso["reference_base_yaw_only"]) {
                reference_base_yaw_only_ = torso["reference_base_yaw_only"].as<bool>();
            }
        }

        if (const YAML::Node task = yaml_node["upper_body_task"]) {
            if (task["com_ref_lpf_alpha"]) {
                upper_body_com_ref_lpf_alpha_ =
                    std::clamp(task["com_ref_lpf_alpha"].as<double>(), 0.0, 1.0);
            }
            if (task["left_hand_task_enabled"]) left_hand_task_enabled_ = task["left_hand_task_enabled"].as<bool>();
            if (task["right_hand_task_enabled"]) right_hand_task_enabled_ = task["right_hand_task_enabled"].as<bool>();
        }
        if (const YAML::Node balance = yaml_node["racket_balance"]) {
            if (balance["enabled"]) racket_balance_enabled_ = balance["enabled"].as<bool>();
            if (balance["ball_pos_gain"]) racket_balance_ball_pos_gain_ = balance["ball_pos_gain"].as<double>();
            if (balance["ball_vel_gain"]) racket_balance_ball_vel_gain_ = balance["ball_vel_gain"].as<double>();
            if (balance["tilt_pos_gain"]) racket_balance_tilt_pos_gain_ = balance["tilt_pos_gain"].as<double>();
            if (balance["tilt_vel_gain"]) racket_balance_tilt_vel_gain_ = balance["tilt_vel_gain"].as<double>();
            if (balance["pos_kp"]) racket_balance_pos_kp_ = balance["pos_kp"].as<double>();
            if (balance["pos_kd"]) racket_balance_pos_kd_ = balance["pos_kd"].as<double>();
            if (balance["normal_kp"]) racket_balance_normal_kp_ = balance["normal_kp"].as<double>();
            if (balance["normal_kd"]) racket_balance_normal_kd_ = balance["normal_kd"].as<double>();
            if (balance["max_xy_offset"]) racket_balance_max_xy_offset_ = balance["max_xy_offset"].as<double>();
            if (balance["max_tilt"]) racket_balance_max_tilt_ = balance["max_tilt"].as<double>();
            if (balance["tip_axis_weight"]) racket_balance_tip_axis_weight_ = balance["tip_axis_weight"].as<double>();
            if (balance["follow_upper_body_com"]) {
                racket_balance_follow_upper_body_com_ = balance["follow_upper_body_com"].as<bool>();
            }
            if (balance["racket_task_scale"]) racket_balance_racket_task_scale_ = balance["racket_task_scale"].as<double>();
            if (balance["racket_normal_task_scale"]) {
                racket_balance_racket_normal_task_scale_ =
                    balance["racket_normal_task_scale"].as<double>();
            }
            if (balance["com_task_scale"]) racket_balance_com_task_scale_ = balance["com_task_scale"].as<double>();
            if (balance["torso_ori_task_scale"]) {
                racket_balance_torso_ori_task_scale_ = balance["torso_ori_task_scale"].as<double>();
            }
            if (balance["capture_radius"]) racket_balance_capture_radius_ = balance["capture_radius"].as<double>();
            if (balance["capture_height_min"]) {
                racket_balance_capture_height_min_ = balance["capture_height_min"].as<double>();
            }
            if (balance["capture_height_max"]) {
                racket_balance_capture_height_max_ = balance["capture_height_max"].as<double>();
            }
        }
        if (const YAML::Node one_hand = yaml_node["one_hand_pingpong"]) {
            if (one_hand["enabled"]) one_hand_pingpong_enabled_ = one_hand["enabled"].as<bool>();
            if (one_hand["start_delay"]) {
                one_hand_pingpong_start_delay_ = std::max(0.0, one_hand["start_delay"].as<double>());
            }
            if (one_hand["target_apex_height"]) {
                one_hand_pingpong_target_apex_height_ =
                    std::max(0.02, one_hand["target_apex_height"].as<double>());
            }
            if (one_hand["contact_clearance"]) {
                one_hand_pingpong_contact_clearance_ =
                    std::max(0.0, one_hand["contact_clearance"].as<double>());
            }
            if (one_hand["min_prediction_time"]) {
                one_hand_pingpong_min_prediction_time_ =
                    std::max(0.0, one_hand["min_prediction_time"].as<double>());
            }
            if (one_hand["max_prediction_time"]) {
                one_hand_pingpong_max_prediction_time_ =
                    std::max(one_hand_pingpong_min_prediction_time_,
                             one_hand["max_prediction_time"].as<double>());
            }
            if (one_hand["max_xy_offset"]) {
                one_hand_pingpong_max_xy_offset_ =
                    std::max(0.0, one_hand["max_xy_offset"].as<double>());
            }
            if (one_hand["stroke_height"]) {
                one_hand_pingpong_stroke_height_ =
                    std::max(0.0, one_hand["stroke_height"].as<double>());
            }
            if (one_hand["apex_error_stroke_gain"]) {
                one_hand_pingpong_apex_error_stroke_gain_ =
                    std::max(0.0, one_hand["apex_error_stroke_gain"].as<double>());
            }
            if (one_hand["max_stroke_height"]) {
                one_hand_pingpong_max_stroke_height_ =
                    std::max(one_hand_pingpong_stroke_height_,
                             one_hand["max_stroke_height"].as<double>());
            }
            if (one_hand["stroke_duration"]) {
                one_hand_pingpong_stroke_duration_ =
                    std::max(1.0e-3, one_hand["stroke_duration"].as<double>());
            }
            if (one_hand["stroke_lead_time"]) {
                one_hand_pingpong_stroke_lead_time_ =
                    std::max(0.0, one_hand["stroke_lead_time"].as<double>());
            }
            if (one_hand["stroke_refractory"]) {
                one_hand_pingpong_stroke_refractory_ =
                    std::max(0.0, one_hand["stroke_refractory"].as<double>());
            }
            if (one_hand["trigger_height_min"]) {
                one_hand_pingpong_trigger_height_min_ = one_hand["trigger_height_min"].as<double>();
            }
            if (one_hand["trigger_height_max"]) {
                one_hand_pingpong_trigger_height_max_ = one_hand["trigger_height_max"].as<double>();
            }
            if (one_hand["trigger_down_vel"]) {
                one_hand_pingpong_trigger_down_vel_ = one_hand["trigger_down_vel"].as<double>();
            }
            if (one_hand["surface_height_min"]) {
                one_hand_pingpong_surface_height_min_ = one_hand["surface_height_min"].as<double>();
            }
            if (one_hand["surface_height_max"]) {
                one_hand_pingpong_surface_height_max_ =
                    std::max(one_hand_pingpong_surface_height_min_,
                             one_hand["surface_height_max"].as<double>());
            }
            if (one_hand["surface_capture_radius"]) {
                one_hand_pingpong_surface_capture_radius_ =
                    std::max(0.0, one_hand["surface_capture_radius"].as<double>());
            }
            if (one_hand["prediction_capture_radius"]) {
                one_hand_pingpong_prediction_capture_radius_ =
                    std::max(0.0, one_hand["prediction_capture_radius"].as<double>());
            }
            if (one_hand["surface_velocity_lead_time"]) {
                one_hand_pingpong_surface_velocity_lead_time_ =
                    std::max(0.0, one_hand["surface_velocity_lead_time"].as<double>());
            }
            if (one_hand["tilt_pos_gain"]) {
                one_hand_pingpong_tilt_pos_gain_ = one_hand["tilt_pos_gain"].as<double>();
            }
            if (one_hand["tilt_vel_gain"]) {
                one_hand_pingpong_tilt_vel_gain_ = one_hand["tilt_vel_gain"].as<double>();
            }
            if (one_hand["max_tilt"]) {
                one_hand_pingpong_max_tilt_ = std::max(0.0, one_hand["max_tilt"].as<double>());
            }
        }
        if (const YAML::Node ik = yaml_node["upper_body_ik"]) {
            if (ik["com_ref_lpf_alpha"]) {
                upper_body_com_ref_lpf_alpha_ =
                    std::clamp(ik["com_ref_lpf_alpha"].as<double>(), 0.0, 1.0);
            }
            if (ik["left_hand_task_enabled"]) left_hand_task_enabled_ = ik["left_hand_task_enabled"].as<bool>();
            if (ik["right_hand_task_enabled"]) right_hand_task_enabled_ = ik["right_hand_task_enabled"].as<bool>();
        }

        if (const YAML::Node wbc = yaml_node["upper_body_wbc"]) {
            if (wbc["enabled"]) upper_body_wbc_enabled_ = wbc["enabled"].as<bool>();
            if (wbc["task_weight"]) upper_body_wbc_task_weight_ = wbc["task_weight"].as<double>();
            if (wbc["qddot_ref_weight"]) upper_body_wbc_qddot_ref_weight_ = wbc["qddot_ref_weight"].as<double>();
            if (wbc["tau_weight"]) upper_body_wbc_tau_weight_ = wbc["tau_weight"].as<double>();
            if (wbc["regularization"]) upper_body_wbc_regularization_ = wbc["regularization"].as<double>();
            if (wbc["com_kp"]) upper_body_wbc_com_kp_ = wbc["com_kp"].as<double>();
            if (wbc["com_kd"]) upper_body_wbc_com_kd_ = wbc["com_kd"].as<double>();
            if (wbc["ori_kp"]) upper_body_wbc_ori_kp_ = wbc["ori_kp"].as<double>();
            if (wbc["ori_kd"]) upper_body_wbc_ori_kd_ = wbc["ori_kd"].as<double>();
            if (wbc["hand_kp"]) upper_body_wbc_hand_kp_ = wbc["hand_kp"].as<double>();
            if (wbc["hand_kd"]) upper_body_wbc_hand_kd_ = wbc["hand_kd"].as<double>();
            if (wbc["posture_kp"]) upper_body_wbc_posture_kp_ = wbc["posture_kp"].as<double>();
            if (wbc["posture_kd"]) upper_body_wbc_posture_kd_ = wbc["posture_kd"].as<double>();
        }

        if (const YAML::Node command = yaml_node["command"]) {
            if (command["vx"]) robot_data_->ctrl.lin_vel_d.x() = command["vx"].as<double>();
            if (command["vy"]) robot_data_->ctrl.lin_vel_d.y() = command["vy"].as<double>();
            if (command["wz"]) robot_data_->ctrl.ang_vel_d.z() = command["wz"].as<double>();
        }

        const YAML::Node ball = yaml_node["ball_prediction"];
        if (ball) {
            ball_initial_pos_ = readVec3(ball["initial_pos"], ball_initial_pos_);
            ball_initial_vel_ = readVec3(ball["initial_vel"], ball_initial_vel_);
            ball_estimator_.setGravity(readVec3(ball["gravity"], Eigen::Vector3d(0.0, 0.0, -9.81)));
            if (ball["radius"]) ball_radius_ = ball["radius"].as<double>();
            if (ball["horizon"]) prediction_horizon_ = ball["horizon"].as<double>();
            if (ball["dt"]) prediction_dt_ = ball["dt"].as<double>();
            if (ball["show_prediction"]) show_ball_prediction_ = ball["show_prediction"].as<bool>();
        }

        const YAML::Node hold = yaml_node["ball_hold"];
        if (hold) {
            if (hold["enabled_on_enter"]) hold_ball_on_enter_ = hold["enabled_on_enter"].as<bool>();
            if (hold["duration"]) hold_ball_duration_ = hold["duration"].as<double>();
            if (hold["racket"]) hold_ball_racket_side_ = readRacketSide(hold["racket"], hold_ball_racket_side_);
            if (hold["clearance"]) hold_ball_clearance_ = hold["clearance"].as<double>();
            hold_ball_release_vel_ = readVec3(hold["release_velocity"], hold_ball_release_vel_);
        }
    } catch (const YAML::Exception& e) {
        std::cerr << "[ FSM_PingpongTaskState ] Error loading config: " << e.what() << std::endl;
    }
}

template <typename T>
Eigen::VectorXd FSM_PingpongTaskState<T>::makeObservation() const
{
    Eigen::Quaterniond base_q = robot_data_->fbk.quat_B;
    if (!std::isfinite(base_q.w()) || !std::isfinite(base_q.x()) ||
        !std::isfinite(base_q.y()) || !std::isfinite(base_q.z()) ||
        base_q.norm() < 1.0e-9) {
        base_q = Eigen::Quaterniond::Identity();
    } else {
        base_q.normalize();
    }

    const Eigen::Vector3d gravity_b = base_q.inverse() * Eigen::Vector3d(0.0, 0.0, -1.0);
    Eigen::Vector3d cmd;
    cmd << robot_data_->ctrl.lin_vel_d.x(),
           robot_data_->ctrl.lin_vel_d.y(),
           robot_data_->ctrl.ang_vel_d.z();

    Eigen::VectorXd q_err = Eigen::VectorXd::Zero(action_dim_);
    Eigen::VectorXd dq_sel = Eigen::VectorXd::Zero(action_dim_);

    for (int i = 0; i < static_cast<int>(kLegPolicySlots.size()); ++i) {
        const int slot = kLegPolicySlots[static_cast<size_t>(i)];
        const int joint = kLegJointIndices[static_cast<size_t>(i)];
        if (slot < action_dim_ && joint < robot_data_->fbk.jpos.size()) {
            q_err(slot) = robot_data_->fbk.jpos(joint) - default_jpos_(joint);
            dq_sel(slot) = robot_data_->policy.obs_joint_vel_scale * robot_data_->fbk.jvel(joint);
        }
    }

    for (int axis = 0; axis < 3; ++axis) {
        const int slot = kTorsoOrientationSlots[static_cast<size_t>(axis)];
        if (slot < action_dim_) {
            q_err(slot) = last_virtual_torso_rpy_(axis);
            dq_sel(slot) = 0.0;
        }
    }

    Eigen::VectorXd obs(3 + 3 + 3 + action_dim_ + action_dim_);
    obs << robot_data_->policy.obs_base_ang_vel_scale * robot_data_->fbk.varphi_B,
           gravity_b,
           cmd,
           q_err,
           dq_sel;
    return obs;
}

template <typename T>
void FSM_PingpongTaskState<T>::updateObservation()
{
    const Eigen::VectorXd obs_now = makeObservation();
    frame_obs_ = Eigen::VectorXd::Zero(frame_obs_dim_);
    frame_obs_.head(std::min<int>(frame_obs_dim_, obs_now.size())) =
        obs_now.head(std::min<int>(frame_obs_dim_, obs_now.size()));
    frame_obs_.tail(action_dim_) = last_action_obs_;

    if (obs_history_.empty()) {
        for (int i = 0; i < std::max(1, robot_data_->policy.history_length); ++i) {
            obs_history_.push_back(frame_obs_);
        }
    } else {
        obs_history_.push_back(frame_obs_);
        while (static_cast<int>(obs_history_.size()) > std::max(1, robot_data_->policy.history_length)) {
            obs_history_.pop_front();
        }
    }

    obs_ = Eigen::VectorXd::Zero(policy_obs_dim_);
    const int omega_offset = 0;
    const int gravity_offset = 3;
    const int cmd_offset = 6;
    const int q_offset = 9;
    const int dq_offset = 9 + action_dim_;
    const int last_action_offset = 9 + 2 * action_dim_;
    int out = 0;

    for (const Eigen::VectorXd& frame : obs_history_) {
        if (out + 3 <= policy_obs_dim_) obs_.segment(out, 3) = frame.segment(omega_offset, 3);
        out += 3;
    }
    for (const Eigen::VectorXd& frame : obs_history_) {
        if (out + 3 <= policy_obs_dim_) obs_.segment(out, 3) = frame.segment(gravity_offset, 3);
        out += 3;
    }
    for (const Eigen::VectorXd& frame : obs_history_) {
        if (out + 3 <= policy_obs_dim_) obs_.segment(out, 3) = frame.segment(cmd_offset, 3);
        out += 3;
    }
    for (const Eigen::VectorXd& frame : obs_history_) {
        if (out + action_dim_ <= policy_obs_dim_) {
            obs_.segment(out, action_dim_) = frame.segment(q_offset, action_dim_);
        }
        out += action_dim_;
    }
    for (const Eigen::VectorXd& frame : obs_history_) {
        if (out + action_dim_ <= policy_obs_dim_) {
            obs_.segment(out, action_dim_) = frame.segment(dq_offset, action_dim_);
        }
        out += action_dim_;
    }
    for (const Eigen::VectorXd& frame : obs_history_) {
        if (out + action_dim_ <= policy_obs_dim_) {
            obs_.segment(out, action_dim_) = frame.segment(last_action_offset, action_dim_);
        }
        out += action_dim_;
    }

    if (!allFinite(obs_)) {
        obs_.setZero();
    }
}

template <typename T>
void FSM_PingpongTaskState<T>::updateAction()
{
    clipped_action_.setZero();
    if (!policy_.isLoaded()) {
        raw_action_ = last_good_raw_action_;
        return;
    }

    const Eigen::VectorXd policy_out = policy_.forward(obs_);
    if (policy_out.size() <= 0 || !allFinite(policy_out)) {
        std::cerr << "[ FSM_PingpongTaskState ] Bad policy output; reusing last finite action." << std::endl;
        raw_action_ = last_good_raw_action_;
    } else {
        raw_action_.setZero();
        const int use_dim = std::min<int>(action_dim_, policy_out.size());
        raw_action_.head(use_dim) = policy_out.head(use_dim);
        last_good_raw_action_ = raw_action_;
    }

    clipped_action_ = raw_action_.unaryExpr(
        [clip = std::max(0.0, robot_data_->policy.action_clip)](double x) {
            return std::clamp(x, -clip, clip);
        });
}

template <typename T>
void FSM_PingpongTaskState<T>::applyPolicyAction(const Eigen::VectorXd& action)
{
    robot_data_->ctrl.jpos_d = default_jpos_;
    robot_data_->ctrl.jvel_d.setZero();

    for (int i = 0; i < static_cast<int>(kLegPolicySlots.size()); ++i) {
        const int slot = kLegPolicySlots[static_cast<size_t>(i)];
        const int joint = kLegJointIndices[static_cast<size_t>(i)];
        if (slot < action.size() && joint < robot_data_->ctrl.jpos_d.size()) {
            robot_data_->ctrl.jpos_d(joint) =
                default_jpos_(joint) + robot_data_->policy.action_scale * action(slot);
        }
    }
}

template <typename T>
bool FSM_PingpongTaskState<T>::initializeKinDynModel()
{
    kin_dyn_ready_ = false;
    try {
        const std::string urdf_path =
            std::string(CMAKE_SOURCE_DIR) + "/" + std::string(g1::model_urdf);
        robot_model_ = std::make_unique<RobotModel<T>>(urdf_path);

        const pinocchio::Model& model = robot_model_->getModel();
        if (model.nq != robot_data_->fbk.qpos.size() || model.nv != robot_data_->fbk.qvel.size()) {
            std::cerr << "[ FSM_PingpongTaskState ] Pinocchio model size mismatch: nq/nv="
                      << model.nq << "/" << model.nv
                      << ", RobotData qpos/qvel="
                      << robot_data_->fbk.qpos.size() << "/" << robot_data_->fbk.qvel.size()
                      << std::endl;
            robot_model_.reset();
            return false;
        }

        kin_dyn_ready_ = robot_model_->initializeUpperBodyKinDyn("waist_yaw_joint", "torso_link");
        if (!kin_dyn_ready_) {
            robot_model_.reset();
        }
    } catch (const std::exception& e) {
        std::cerr << "[ FSM_PingpongTaskState ] Failed to initialize Pinocchio RobotModel: "
                  << e.what() << std::endl;
        robot_model_.reset();
        kin_dyn_ready_ = false;
    }

    return kin_dyn_ready_;
}

template <typename T>
bool FSM_PingpongTaskState<T>::initializeReferenceModel()
{
    if (ref_data_) {
        mj_deleteData(ref_data_);
        ref_data_ = nullptr;
    }
    if (ref_model_) {
        mj_deleteModel(ref_model_);
        ref_model_ = nullptr;
    }

    ref_action_qpos_addr_.fill(-1);

    const std::string ref_xml =
        std::string(CMAKE_SOURCE_DIR) + "/" + std::string(g1_reduced_order::model_xml);
    char error[1024] = "";
    ref_model_ = mj_loadXML(ref_xml.c_str(), nullptr, error, sizeof(error));
    if (!ref_model_) {
        std::cerr << "[ FSM_PingpongTaskState ] Failed to load reduced reference model: "
                  << error << std::endl;
        return false;
    }

    ref_data_ = mj_makeData(ref_model_);
    if (!ref_data_) {
        std::cerr << "[ FSM_PingpongTaskState ] Failed to allocate reference mjData." << std::endl;
        mj_deleteModel(ref_model_);
        ref_model_ = nullptr;
        return false;
    }

    ref_torso_body_id_ = mj_name2id(
        ref_model_,
        mjOBJ_BODY,
        std::string(g1_reduced_order::reference_body).c_str());
    if (ref_torso_body_id_ < 0) {
        std::cerr << "[ FSM_PingpongTaskState ] Reference torso body not found: "
                  << g1_reduced_order::reference_body << std::endl;
        return false;
    }

    bool ok = true;
    for (int slot = 0; slot < kPolicyActionDim; ++slot) {
        const int joint_id = mj_name2id(
            ref_model_,
            mjOBJ_JOINT,
            kReferenceActionJointNames[static_cast<size_t>(slot)]);
        if (joint_id < 0) {
            std::cerr << "[ FSM_PingpongTaskState ] Reference joint not found: "
                      << kReferenceActionJointNames[static_cast<size_t>(slot)] << std::endl;
            ok = false;
            continue;
        }
        ref_action_qpos_addr_[static_cast<size_t>(slot)] = ref_model_->jnt_qposadr[joint_id];
    }

    return ok;
}

template <typename T>
bool FSM_PingpongTaskState<T>::updateReferenceFromAction(const Eigen::VectorXd& action)
{
    if (!ref_model_ || !ref_data_ || ref_torso_body_id_ < 0) {
        return false;
    }

    Eigen::Quaterniond base_q = robot_data_->fbk.quat_B;
    if (base_q.norm() < 1.0e-9) {
        base_q = Eigen::Quaterniond::Identity();
    } else {
        base_q.normalize();
    }

    ref_data_->qpos[0] = robot_data_->fbk.p_B.x();
    ref_data_->qpos[1] = robot_data_->fbk.p_B.y();
    ref_data_->qpos[2] = robot_data_->fbk.p_B.z();
    const Eigen::Quaterniond ref_base_q = reference_base_yaw_only_ ? yawOnlyQuaternion(base_q) : base_q;
    ref_data_->qpos[3] = ref_base_q.w();
    ref_data_->qpos[4] = ref_base_q.x();
    ref_data_->qpos[5] = ref_base_q.y();
    ref_data_->qpos[6] = ref_base_q.z();

    Eigen::Vector3d torso_rpy = Eigen::Vector3d::Zero();
    for (int slot = 0; slot < std::min<int>(kPolicyActionDim, action.size()); ++slot) {
        const int qpos_addr = ref_action_qpos_addr_[static_cast<size_t>(slot)];
        if (qpos_addr < 0) {
            continue;
        }

        double q_ref = 0.0;
        const auto ori_it = std::find(kTorsoOrientationSlots.begin(), kTorsoOrientationSlots.end(), slot);
        if (ori_it != kTorsoOrientationSlots.end()) {
            const int axis = static_cast<int>(std::distance(kTorsoOrientationSlots.begin(), ori_it));
            q_ref = std::clamp(
                virtual_torso_orientation_scale_ * robot_data_->policy.action_scale * action(slot),
                -kVirtualTorsoOrientationLimit(axis),
                kVirtualTorsoOrientationLimit(axis));
            torso_rpy(axis) = q_ref;
        } else {
            const int robot_joint = kReferenceActionFullJointIndex[static_cast<size_t>(slot)];
            if (robot_joint >= 0 && robot_joint < default_jpos_.size()) {
                q_ref = default_jpos_(robot_joint) + robot_data_->policy.action_scale * action(slot);
            }
        }

        ref_data_->qpos[qpos_addr] = q_ref;
    }

    for (int i = 0; i < ref_model_->nv; ++i) {
        ref_data_->qvel[i] = 0.0;
    }

    mj_forward(ref_model_, ref_data_);

    last_virtual_torso_rpy_ = torso_rpy;
    robot_data_->ctrl.upper_body_com_ref =
        Eigen::Map<const Eigen::Vector3d>(ref_data_->xipos + 3 * ref_torso_body_id_);
    robot_data_->ctrl.upper_body_quat_ref = ref_base_q;
    return true;
}

template <typename T>
void FSM_PingpongTaskState<T>::updateUpperBodyReferences()
{
    Eigen::Quaterniond base_q = robot_data_->fbk.quat_B;
    if (base_q.norm() < 1.0e-9) {
        base_q = Eigen::Quaterniond::Identity();
    } else {
        base_q.normalize();
    }

    if (!updateReferenceFromAction(clipped_action_)) {
        robot_data_->ctrl.upper_body_com_ref =
            robot_data_->fbk.p_B + yawOnlyQuaternion(base_q) * kFallbackTorsoComLocal;
        robot_data_->ctrl.upper_body_quat_ref = yawOnlyQuaternion(base_q);
    }

    if (!upper_body_com_ref_filter_initialized_ || !allFinite(upper_body_com_ref_filtered_)) {
        upper_body_com_ref_filtered_ = robot_data_->ctrl.upper_body_com_ref;
        upper_body_com_ref_filter_initialized_ = true;
    } else {
        upper_body_com_ref_filtered_ =
            upper_body_com_ref_lpf_alpha_ * robot_data_->ctrl.upper_body_com_ref +
            (1.0 - upper_body_com_ref_lpf_alpha_) * upper_body_com_ref_filtered_;
    }
    robot_data_->ctrl.upper_body_com_ref_filtered = upper_body_com_ref_filtered_;
    robot_data_->ctrl.upper_body_com_ref_lpf_alpha = upper_body_com_ref_lpf_alpha_;

    if (left_hand_task_enabled_ && robot_data_->fbk.left_hand_pos_valid) {
        if (!left_hand_anchor_initialized_ || !allFinite(left_hand_anchor_)) {
            left_hand_anchor_ = robot_data_->fbk.left_hand_pos;
            left_hand_anchor_initialized_ = true;
        }
        robot_data_->ctrl.left_hand_pos_ref = left_hand_anchor_;
    } else {
        robot_data_->ctrl.left_hand_pos_ref = robot_data_->fbk.left_hand_pos;
    }

    if (right_hand_task_enabled_ && robot_data_->fbk.right_hand_pos_valid) {
        if (!right_hand_anchor_initialized_ || !allFinite(right_hand_anchor_)) {
            right_hand_anchor_ = robot_data_->fbk.right_hand_pos;
            right_hand_anchor_initialized_ = true;
        }
        robot_data_->ctrl.right_hand_pos_ref = right_hand_anchor_;
    } else {
        robot_data_->ctrl.right_hand_pos_ref = robot_data_->fbk.right_hand_pos;
    }

    right_racket_balance_active_ = false;
    right_racket_task_active_ = false;

    if (robot_data_->fbk.right_pingpong_hit_valid) {
        const bool hold_ball_active = robot_data_->ctrl.pingpong_hold_ball_on_racket;
        Eigen::Quaterniond base_yaw_quat = yawOnlyQuaternion(robot_data_->fbk.quat_B);
        Eigen::Matrix3d base_yaw_R = base_yaw_quat.toRotationMatrix();

        if (!right_racket_anchor_initialized_ || !allFinite(right_racket_anchor_)) {
            right_racket_anchor_ = robot_data_->fbk.right_pingpong_hit_pos;
            right_racket_home_com_offset_yaw_ =
                base_yaw_R.transpose() * (robot_data_->fbk.right_pingpong_hit_pos - upper_body_com_ref_filtered_);
            right_racket_tip_axis_home_yaw_ = projectToPlane(
                base_yaw_R.transpose() * robot_data_->fbk.right_pingpong_hit_rot.col(0),
                Eigen::Vector3d::UnitZ(),
                Eigen::Vector3d::UnitX());
            right_racket_anchor_initialized_ = true;
        }

        Eigen::Vector3d pos_ref = right_racket_anchor_;
        Eigen::Vector3d tip_axis_ref = base_yaw_R * right_racket_tip_axis_home_yaw_;
        if (racket_balance_follow_upper_body_com_ &&
            right_racket_anchor_initialized_ &&
            allFinite(upper_body_com_ref_filtered_)) {
            pos_ref = upper_body_com_ref_filtered_ + base_yaw_R * right_racket_home_com_offset_yaw_;
        }
        Eigen::Vector3d normal_ref = Eigen::Vector3d::UnitZ();

        if (one_hand_pingpong_enabled_) {
            const Eigen::Vector3d home_pos = pos_ref;
            updateOneHandPingpongReference(home_pos, pos_ref, normal_ref);
            right_racket_balance_active_ = one_hand_pingpong_prediction_valid_;
            right_racket_task_active_ = hold_ball_active || right_racket_balance_active_;
        } else if (racket_balance_enabled_ && current_ball_valid_) {
            Eigen::Vector3d racket_normal = robot_data_->fbk.right_pingpong_hit_normal;
            if (racket_normal.norm() < 1.0e-9) {
                racket_normal = Eigen::Vector3d::UnitZ();
            } else {
                racket_normal.normalize();
            }
            const Eigen::Vector3d ball_rel = current_ball_pos_ - robot_data_->fbk.right_pingpong_hit_pos;
            const double ball_height = ball_rel.dot(racket_normal);
            const Eigen::Vector3d ball_rel_tangent = ball_rel - ball_height * racket_normal;
            const bool ball_in_capture_region =
                ball_rel_tangent.norm() <= racket_balance_capture_radius_ &&
                ball_height >= racket_balance_capture_height_min_ &&
                ball_height <= racket_balance_capture_height_max_;

            right_racket_balance_active_ = ball_in_capture_region;
            right_racket_task_active_ = hold_ball_active || ball_in_capture_region;

            if (ball_in_capture_region) {
                const Eigen::Vector3d ball_vel_rel =
                    current_ball_vel_ - robot_data_->fbk.right_pingpong_hit_vel;
                const Eigen::Vector3d ball_vel_tangent =
                    ball_vel_rel - ball_vel_rel.dot(racket_normal) * racket_normal;

                const Eigen::Vector3d platform_offset =
                    limitNorm3(racket_balance_ball_pos_gain_ * ball_rel_tangent +
                                   racket_balance_ball_vel_gain_ * ball_vel_tangent,
                               racket_balance_max_xy_offset_);
                pos_ref += platform_offset;

                Eigen::Vector3d desired_acc_tangent =
                    -racket_balance_tilt_pos_gain_ * ball_rel_tangent -
                    racket_balance_tilt_vel_gain_ * ball_vel_tangent;
                const Eigen::Vector3d normal_tangent =
                    limitNorm3(desired_acc_tangent / 9.81, racket_balance_max_tilt_);
                normal_ref = normalizedOr(Eigen::Vector3d::UnitZ() + normal_tangent,
                                          Eigen::Vector3d::UnitZ());
            }
        } else {
            right_racket_task_active_ = hold_ball_active;
        }

        right_racket_pos_ref_ = pos_ref;
        right_racket_normal_ref_ = normal_ref;
        right_racket_tip_axis_ref_ = tip_axis_ref;
    }
}

template <typename T>
void FSM_PingpongTaskState<T>::updateOneHandPingpongReference(const Eigen::Vector3d& home_pos,
                                                              Eigen::Vector3d& pos_ref,
                                                              Eigen::Vector3d& normal_ref)
{
    one_hand_pingpong_prediction_valid_ = false;
    if (!current_ball_valid_ || !robot_data_->fbk.right_pingpong_hit_valid) {
        return;
    }
    if (robot_data_->ctrl.pingpong_hold_ball_on_racket) {
        return;
    }
    if (hold_ball_on_enter_ && hold_ball_duration_ >= 0.0 &&
        this->state_time < hold_ball_duration_ + one_hand_pingpong_start_delay_) {
        return;
    }

    const Eigen::Vector3d racket_pos = robot_data_->fbk.right_pingpong_hit_pos;
    Eigen::Vector3d racket_normal = robot_data_->fbk.right_pingpong_hit_normal;
    if (racket_normal.norm() < 1.0e-9) {
        racket_normal = Eigen::Vector3d::UnitZ();
    } else {
        racket_normal.normalize();
    }

    const double contact_z = home_pos.z() + one_hand_pingpong_contact_clearance_;
    const Eigen::Vector3d ball_rel = current_ball_pos_ - racket_pos;
    const double ball_height = ball_rel.dot(racket_normal);
    const Eigen::Vector3d ball_rel_tangent = ball_rel - ball_height * racket_normal;
    const double ball_normal_vel =
        (current_ball_vel_ - robot_data_->fbk.right_pingpong_hit_vel).dot(racket_normal);
    const bool ball_on_surface =
        ball_rel_tangent.norm() <= one_hand_pingpong_surface_capture_radius_ &&
        ball_height >= one_hand_pingpong_surface_height_min_ &&
        ball_height <= one_hand_pingpong_surface_height_max_;
    const bool ball_near_contact =
        ball_height >= one_hand_pingpong_trigger_height_min_ &&
        ball_height <= one_hand_pingpong_trigger_height_max_ &&
        ball_normal_vel <= one_hand_pingpong_trigger_down_vel_;

    double contact_time = this->state_time + one_hand_pingpong_max_prediction_time_;
    bool contact_time_valid = ball_estimator_.predictTimeAtHeight(
        this->state_time,
        contact_z,
        one_hand_pingpong_min_prediction_time_,
        one_hand_pingpong_max_prediction_time_,
        contact_time);

    if (!contact_time_valid && !ball_near_contact && !ball_on_surface) {
        return;
    }

    pingpong::BallState predicted_contact =
        contact_time_valid ? ball_estimator_.predict(contact_time) : ball_estimator_.state();
    if (ball_on_surface || !contact_time_valid) {
        predicted_contact.pos = current_ball_pos_;
        predicted_contact.vel = current_ball_vel_;
        predicted_contact.time = this->state_time;
        predicted_contact.valid = true;
    }
    if (ball_on_surface && one_hand_pingpong_surface_velocity_lead_time_ > 0.0) {
        predicted_contact.pos +=
            one_hand_pingpong_surface_velocity_lead_time_ * current_ball_vel_;
        predicted_contact.pos.z() = current_ball_pos_.z();
    }
    Eigen::Vector3d raw_xy_offset = predicted_contact.pos - home_pos;
    raw_xy_offset.z() = 0.0;
    if (!ball_on_surface &&
        raw_xy_offset.norm() > one_hand_pingpong_prediction_capture_radius_) {
        return;
    }
    Eigen::Vector3d contact_ref = home_pos;
    contact_ref.z() = home_pos.z();
    Eigen::Vector3d xy_offset = raw_xy_offset;
    xy_offset = limitNorm3(xy_offset, one_hand_pingpong_max_xy_offset_);
    contact_ref += xy_offset;

    const bool stroke_allowed =
        one_hand_pingpong_last_stroke_time_ < 0.0 ||
        this->state_time - one_hand_pingpong_last_stroke_time_ >= one_hand_pingpong_stroke_refractory_;
    const bool predicted_contact_soon =
        contact_time_valid &&
        contact_time - this->state_time <= one_hand_pingpong_stroke_lead_time_ &&
        predicted_contact.vel.z() <= 0.0;

    if (!one_hand_pingpong_stroke_active_ &&
        stroke_allowed &&
        (ball_near_contact || predicted_contact_soon)) {
        one_hand_pingpong_stroke_active_ = true;
        one_hand_pingpong_stroke_start_time_ = this->state_time;
        one_hand_pingpong_last_stroke_time_ = this->state_time;
    }

    const double gravity_mag = 9.81;
    const double ball_height_above_contact =
        std::max(0.0, current_ball_pos_.z() - contact_z);
    const double upward_speed = std::max(0.0, current_ball_vel_.z());
    const double measured_apex_height =
        ball_height_above_contact + upward_speed * upward_speed / (2.0 * gravity_mag);
    const double apex_error =
        one_hand_pingpong_target_apex_height_ - measured_apex_height;
    const double stroke_amplitude = std::clamp(
        one_hand_pingpong_stroke_height_ +
            one_hand_pingpong_apex_error_stroke_gain_ * apex_error,
        0.0,
        one_hand_pingpong_max_stroke_height_);

    double stroke_offset = 0.0;
    if (one_hand_pingpong_stroke_active_) {
        const double phase =
            (this->state_time - one_hand_pingpong_stroke_start_time_) /
            one_hand_pingpong_stroke_duration_;
        if (phase >= 1.0) {
            one_hand_pingpong_stroke_active_ = false;
        } else if (phase >= 0.0) {
            stroke_offset = stroke_amplitude * std::sin(kPi * phase);
        }
    }

    contact_ref.z() += stroke_offset;
    pos_ref = contact_ref;

    Eigen::Vector3d ball_vel_tangent = current_ball_vel_;
    ball_vel_tangent.z() = 0.0;
    Eigen::Vector3d tilt_tangent =
        -one_hand_pingpong_tilt_pos_gain_ * xy_offset -
        one_hand_pingpong_tilt_vel_gain_ * ball_vel_tangent;
    tilt_tangent.z() = 0.0;
    tilt_tangent = limitNorm3(tilt_tangent, one_hand_pingpong_max_tilt_);
    normal_ref = normalizedOr(Eigen::Vector3d::UnitZ() + tilt_tangent,
                              Eigen::Vector3d::UnitZ());

    one_hand_pingpong_contact_ref_ = contact_ref;
    one_hand_pingpong_apex_ref_ =
        Eigen::Vector3d(contact_ref.x(),
                        contact_ref.y(),
                        home_pos.z() + one_hand_pingpong_contact_clearance_ +
                            one_hand_pingpong_target_apex_height_);
    one_hand_pingpong_prediction_valid_ =
        predicted_contact.valid && (contact_time_valid || ball_near_contact || ball_on_surface);
}

template <typename T>
void FSM_PingpongTaskState<T>::updateModel()
{
    robot_data_->fbk.upper_body_com_valid = false;
    robot_data_->fbk.upper_body_ori_valid = false;
    robot_data_->fbk.left_hand_pos_valid = false;
    robot_data_->fbk.right_hand_pos_valid = false;
    robot_data_->fbk.gravity_torq.setZero();

    if (!kin_dyn_ready_ || !robot_model_) {
        return;
    }

    if (!robot_model_->computeUpperBodyKinDyn(robot_data_->fbk.qpos, robot_data_->fbk.qvel)) {
        return;
    }

    robot_data_->fbk.p_CoM = robot_model_->p_CoM_;
    robot_data_->fbk.pdot_CoM = robot_model_->pdot_CoM_;
    robot_data_->fbk.upper_body_com = robot_model_->upper_body_com_;
    robot_data_->fbk.upper_body_com_vel = robot_model_->upper_body_com_vel_;
    robot_data_->fbk.upper_body_quat = robot_model_->upper_body_quat_;
    robot_data_->fbk.left_hand_pos = robot_model_->left_hand_pos_;
    robot_data_->fbk.left_hand_vel = robot_model_->left_hand_vel_;
    robot_data_->fbk.right_hand_pos = robot_model_->right_hand_pos_;
    robot_data_->fbk.right_hand_vel = robot_model_->right_hand_vel_;

    robot_data_->fbk.upper_body_com_jac.setZero();
    robot_data_->fbk.upper_body_ori_jac.setZero();
    robot_data_->fbk.left_hand_pos_jac.setZero();
    robot_data_->fbk.right_hand_pos_jac.setZero();
    for (int i = 0; i < num_act_joint; ++i) {
        robot_data_->fbk.upper_body_com_jac.col(i) = robot_model_->J_upper_body_com_.col(i + kFloatingBaseDof);
        robot_data_->fbk.upper_body_ori_jac.col(i) = robot_model_->J_upper_body_ori_.col(i + kFloatingBaseDof);
        robot_data_->fbk.left_hand_pos_jac.col(i) = robot_model_->J_left_hand_pos_.col(i + kFloatingBaseDof);
        robot_data_->fbk.right_hand_pos_jac.col(i) = robot_model_->J_right_hand_pos_.col(i + kFloatingBaseDof);
        if (i + kFloatingBaseDof < robot_model_->gravity_torq_.size()) {
            robot_data_->fbk.gravity_torq(i) = robot_model_->gravity_torq_(i + kFloatingBaseDof);
        }
    }

    robot_data_->fbk.upper_body_com_valid = true;
    robot_data_->fbk.upper_body_ori_valid = true;
    robot_data_->fbk.left_hand_pos_valid = robot_model_->left_hand_kin_ready_;
    robot_data_->fbk.right_hand_pos_valid = robot_model_->right_hand_kin_ready_;
}

template <typename T>
void FSM_PingpongTaskState<T>::applyUpperBodyWbcTorque()
{
    if (!upper_body_wbc_enabled_ || !upper_body_wbc_ || !kin_dyn_ready_ || !robot_model_) {
        return;
    }
    if (!robot_data_->fbk.upper_body_com_valid || !robot_data_->fbk.upper_body_ori_valid) {
        return;
    }
    if (robot_model_->M_mat_.rows() != robot_model_->nv_ ||
        robot_model_->M_mat_.cols() != robot_model_->nv_ ||
        robot_model_->nle_.size() != robot_model_->nv_) {
        return;
    }

    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(kUpperBodyDof, kUpperBodyDof);
    Eigen::VectorXd h = Eigen::VectorXd::Zero(kUpperBodyDof);
    Eigen::VectorXd qdot = Eigen::VectorXd::Zero(kUpperBodyDof);
    Eigen::VectorXd qddot_ref = Eigen::VectorXd::Zero(kUpperBodyDof);
    for (int i = 0; i < kUpperBodyDof; ++i) {
        const int joint_i = kUpperBodyJointIndices[static_cast<size_t>(i)];
        const int vi = joint_i + kFloatingBaseDof;
        h(i) = robot_model_->nle_(vi);
        qdot(i) = robot_model_->xidot_(vi);
        qddot_ref(i) =
            upper_body_wbc_posture_kp_ * (default_jpos_(joint_i) - robot_data_->fbk.jpos(joint_i))
            - upper_body_wbc_posture_kd_ * qdot(i);
        for (int j = 0; j < kUpperBodyDof; ++j) {
            const int joint_j = kUpperBodyJointIndices[static_cast<size_t>(j)];
            M(i, j) = robot_model_->M_mat_(vi, joint_j + kFloatingBaseDof);
        }
    }

    constexpr int kMaxTaskRows = 1 + 3 + 2 + 3 + 3 + 3 + 3;
    Eigen::MatrixXd J_task = Eigen::MatrixXd::Zero(kMaxTaskRows, kUpperBodyDof);
    Eigen::VectorXd xddot_d = Eigen::VectorXd::Zero(kMaxTaskRows);
    int task_row = 0;

    auto appendTask = [&](const Eigen::MatrixXd& J,
                          const Eigen::VectorXd& xddot,
                          double scale) {
        if (J.rows() == 0 || scale <= 0.0) {
            return;
        }
        const int rows = static_cast<int>(J.rows());
        J_task.block(task_row, 0, rows, kUpperBodyDof) = scale * J;
        xddot_d.segment(task_row, rows) = scale * xddot;
        task_row += rows;
    };

    auto upperColumns = [&](const Eigen::MatrixXd& J_full) {
        Eigen::MatrixXd J_upper(J_full.rows(), kUpperBodyDof);
        for (int i = 0; i < kUpperBodyDof; ++i) {
            const int joint = kUpperBodyJointIndices[static_cast<size_t>(i)];
            J_upper.col(i) = J_full.col(joint + kFloatingBaseDof);
        }
        return J_upper;
    };

    auto robotUpperColumns = [&](const Eigen::MatrixXd& J_robot) {
        Eigen::MatrixXd J_upper(J_robot.rows(), kUpperBodyDof);
        for (int i = 0; i < kUpperBodyDof; ++i) {
            const int joint = kUpperBodyJointIndices[static_cast<size_t>(i)];
            J_upper.col(i) = J_robot.col(joint);
        }
        return J_upper;
    };

    const double torso_task_scale =
        racket_balance_enabled_ ? std::max(0.0, racket_balance_torso_ori_task_scale_) : 1.0;
    const double com_task_scale =
        racket_balance_enabled_ ? std::max(0.0, racket_balance_com_task_scale_) : 1.0;
    const double racket_task_scale =
        racket_balance_enabled_ ? std::max(0.0, racket_balance_racket_task_scale_) : 1.0;
    const double racket_normal_task_scale =
        racket_balance_enabled_
            ? std::max(0.0,
                       racket_balance_racket_normal_task_scale_ >= 0.0
                           ? racket_balance_racket_normal_task_scale_
                           : racket_balance_racket_task_scale_)
            : 1.0;

    Eigen::Quaterniond q_ref = robot_data_->ctrl.upper_body_quat_ref;
    if (q_ref.norm() < 1.0e-9) {
        q_ref = Eigen::Quaterniond::Identity();
    } else {
        q_ref.normalize();
    }
    const Eigen::Vector3d roll_axis_world = q_ref * Eigen::Vector3d::UnitX();
    const Eigen::Vector3d pitch_axis_world = q_ref * Eigen::Vector3d::UnitY();
    const Eigen::Vector3d yaw_axis_world = q_ref * Eigen::Vector3d::UnitZ();

    const Eigen::Vector3d ori_err =
        orientationErrorWorld(robot_data_->ctrl.upper_body_quat_ref, robot_data_->fbk.upper_body_quat);
    const Eigen::Vector3d ori_vel = robot_model_->J_upper_body_ori_ * robot_model_->xidot_;
    const Eigen::MatrixXd J_ori_upper = upperColumns(robot_model_->J_upper_body_ori_);

    Eigen::MatrixXd J_pitch(1, kUpperBodyDof);
    J_pitch.row(0) = pitch_axis_world.transpose() * J_ori_upper;
    Eigen::VectorXd pitch_xddot(1);
    pitch_xddot << upper_body_wbc_ori_kp_ * pitch_axis_world.dot(ori_err)
                   - upper_body_wbc_ori_kd_ * pitch_axis_world.dot(ori_vel);
    appendTask(J_pitch, pitch_xddot, torso_task_scale);

    const Eigen::MatrixXd J_com_upper = upperColumns(robot_model_->J_upper_body_com_);
    const Eigen::Vector3d com_xddot =
        upper_body_wbc_com_kp_ * (upper_body_com_ref_filtered_ - robot_data_->fbk.upper_body_com)
        - upper_body_wbc_com_kd_ * robot_data_->fbk.upper_body_com_vel;
    appendTask(J_com_upper, com_xddot, com_task_scale);

    Eigen::MatrixXd J_roll_yaw(2, kUpperBodyDof);
    J_roll_yaw.row(0) = roll_axis_world.transpose() * J_ori_upper;
    J_roll_yaw.row(1) = yaw_axis_world.transpose() * J_ori_upper;
    Eigen::VectorXd roll_yaw_xddot(2);
    roll_yaw_xddot << upper_body_wbc_ori_kp_ * roll_axis_world.dot(ori_err)
                       - upper_body_wbc_ori_kd_ * roll_axis_world.dot(ori_vel),
                      upper_body_wbc_ori_kp_ * yaw_axis_world.dot(ori_err)
                       - upper_body_wbc_ori_kd_ * yaw_axis_world.dot(ori_vel);
    appendTask(J_roll_yaw, roll_yaw_xddot, torso_task_scale);

    if (left_hand_task_enabled_ && robot_data_->fbk.left_hand_pos_valid) {
        const Eigen::MatrixXd J_left_upper = upperColumns(robot_model_->J_left_hand_pos_);
        const Eigen::Vector3d left_xddot =
            upper_body_wbc_hand_kp_ * (robot_data_->ctrl.left_hand_pos_ref - robot_data_->fbk.left_hand_pos)
            - upper_body_wbc_hand_kd_ * robot_data_->fbk.left_hand_vel;
        appendTask(J_left_upper, left_xddot, 1.0);
    }

    if (right_hand_task_enabled_ && robot_data_->fbk.right_hand_pos_valid) {
        const Eigen::MatrixXd J_right_upper = upperColumns(robot_model_->J_right_hand_pos_);
        const Eigen::Vector3d right_xddot =
            upper_body_wbc_hand_kp_ * (robot_data_->ctrl.right_hand_pos_ref - robot_data_->fbk.right_hand_pos)
            - upper_body_wbc_hand_kd_ * robot_data_->fbk.right_hand_vel;
        appendTask(J_right_upper, right_xddot, 1.0);
    }

    if (racket_balance_enabled_ && right_racket_task_active_ &&
        robot_data_->fbk.right_pingpong_hit_valid) {
        const Eigen::MatrixXd J_racket_pos_upper =
            robotUpperColumns(robot_data_->fbk.right_pingpong_hit_pos_jac);
        const Eigen::Vector3d racket_pos_xddot =
            racket_balance_pos_kp_ * (right_racket_pos_ref_ - robot_data_->fbk.right_pingpong_hit_pos)
            - racket_balance_pos_kd_ * robot_data_->fbk.right_pingpong_hit_vel;
        appendTask(J_racket_pos_upper, racket_pos_xddot, racket_task_scale);

        const Eigen::MatrixXd J_racket_ori_upper =
            robotUpperColumns(robot_data_->fbk.right_pingpong_hit_ori_jac);
        Eigen::Vector3d current_normal = robot_data_->fbk.right_pingpong_hit_normal;
        if (current_normal.norm() < 1.0e-9) {
            current_normal = Eigen::Vector3d::UnitZ();
        } else {
            current_normal.normalize();
        }
        Eigen::Vector3d normal_ref = right_racket_normal_ref_;
        if (normal_ref.norm() < 1.0e-9) {
            normal_ref = Eigen::Vector3d::UnitZ();
        } else {
            normal_ref.normalize();
        }
        const Eigen::Vector3d racket_omega =
            robot_data_->fbk.right_pingpong_hit_ori_jac * robot_data_->fbk.jvel;
        const Eigen::Vector3d current_tip_axis = projectToPlane(
            robot_data_->fbk.right_pingpong_hit_rot.col(0),
            current_normal,
            Eigen::Vector3d::UnitX());
        const Eigen::Vector3d tip_axis_ref = projectToPlane(
            right_racket_tip_axis_ref_,
            normal_ref,
            current_tip_axis);
        const Eigen::Vector3d racket_ori_err =
            current_normal.cross(normal_ref) +
            std::max(0.0, racket_balance_tip_axis_weight_) * current_tip_axis.cross(tip_axis_ref);
        const Eigen::Vector3d normal_xddot =
            racket_balance_normal_kp_ * racket_ori_err - racket_balance_normal_kd_ * racket_omega;
        appendTask(J_racket_ori_upper, normal_xddot, racket_normal_task_scale);
    }

    Eigen::MatrixXd J_used = J_task.topRows(task_row);
    Eigen::VectorXd xddot_used = xddot_d.head(task_row);
    Eigen::MatrixXd Jdot_used = Eigen::MatrixXd::Zero(task_row, kUpperBodyDof);

    if (!allFinite(M) || !allFinite(h) || !allFinite(qdot) ||
        !allFinite(qddot_ref) || !allFinite(J_used) || !allFinite(xddot_used)) {
        return;
    }

    const DecomposedWBC::Solution solution =
        upper_body_wbc_->solve(M, h, J_used, Jdot_used, qdot, xddot_used, qddot_ref);
    if (!solution.solved || !allFinite(solution.tau)) {
        return;
    }

    for (int i = 0; i < kUpperBodyDof; ++i) {
        const int joint = kUpperBodyJointIndices[static_cast<size_t>(i)];
        robot_data_->ctrl.torq_d(joint) = solution.tau(i);
    }
}

template <typename T>
void FSM_PingpongTaskState<T>::updateAppliedActionObservation(const Eigen::VectorXd& action)
{
    last_action_obs_ = Eigen::VectorXd::Zero(action_dim_);
    const int use_dim = std::min<int>(action_dim_, action.size());
    if (use_dim > 0) {
        last_action_obs_.head(use_dim) = action.head(use_dim);
    }

    const double denom = virtual_torso_orientation_scale_ * robot_data_->policy.action_scale;
    for (int axis = 0; axis < 3; ++axis) {
        const int slot = kTorsoOrientationSlots[static_cast<size_t>(axis)];
        if (slot < use_dim && std::abs(denom) > 1.0e-12) {
            const double applied_delta = std::clamp(
                denom * action(slot),
                -kVirtualTorsoOrientationLimit(axis),
                kVirtualTorsoOrientationLimit(axis));
            last_action_obs_(slot) = applied_delta / denom;
        }
    }
}

template <typename T>
void FSM_PingpongTaskState<T>::updateCommand()
{
    if (loop_count_ % std::max(1, robot_data_->policy.policy_decimation) == 0) {
        updateObservation();
        updateAction();
    }

    applyPolicyAction(clipped_action_);
    updateUpperBodyReferences();
    updateAppliedActionObservation(clipped_action_);

    robot_data_->ctrl.torq_d =
        robot_data_->param.Kp.asDiagonal() * (robot_data_->ctrl.jpos_d - robot_data_->fbk.jpos)
        + robot_data_->param.Kd.asDiagonal() * (robot_data_->ctrl.jvel_d - robot_data_->fbk.jvel);

    for (int i = kUpperBodyFirstJointIndex; i < robot_data_->ctrl.torq_d.size(); ++i) {
        robot_data_->ctrl.torq_d(i) += robot_data_->fbk.gravity_torq(i);
    }
    applyUpperBodyWbcTorque();

    if (debug_print_every_ > 0 && (loop_count_ % debug_print_every_) == 0) {
        std::cout << "[ FSM_PingpongTaskState ] loop=" << loop_count_
                  << " com_ref=" << robot_data_->ctrl.upper_body_com_ref.transpose()
                  << " com_ref_filt=" << robot_data_->ctrl.upper_body_com_ref_filtered.transpose()
                  << " right_hand_ref=" << robot_data_->ctrl.right_hand_pos_ref.transpose()
                  << std::endl;
    }

    ++loop_count_;
}

template <typename T>
void FSM_PingpongTaskState<T>::updateBallState()
{
    if (hold_ball_on_enter_ && hold_ball_duration_ >= 0.0 && this->state_time >= hold_ball_duration_) {
        robot_data_->ctrl.pingpong_hold_ball_on_racket = false;
    }

    current_ball_pos_.setZero();
    current_ball_vel_.setZero();
    current_ball_valid_ = false;

    if (robot_data_->fbk.pingpong_ball_valid) {
        current_ball_pos_ = robot_data_->fbk.pingpong_ball_pos;
        current_ball_vel_ = robot_data_->fbk.pingpong_ball_vel;
        current_ball_valid_ = true;
        ball_estimator_.observe(current_ball_pos_, this->state_time);
    }
}

template <typename T>
void FSM_PingpongTaskState<T>::updateVisualization()
{
    if (!viz_) return;

    if (!current_ball_valid_) {
        viz_->remove("pingpong/current_ball");
        viz_->remove("pingpong/current_ball_label");
    }
    if (!show_ball_prediction_ || !right_racket_balance_active_) {
        viz_->remove("pingpong/predicted_ball_trajectory");
    }
    if (!one_hand_pingpong_enabled_ || !one_hand_pingpong_prediction_valid_) {
        viz_->remove("pingpong/juggle/contact_target");
        viz_->remove("pingpong/juggle/apex_target");
        viz_->remove("pingpong/juggle/contact_to_apex");
    }
    if (!right_racket_balance_active_) {
        viz_->remove("pingpong/right_racket_ref");
        viz_->remove("pingpong/right_racket_normal_ref");
        viz_->remove("pingpong/ball_xy_error");
    }

    if (current_ball_valid_) {
        viz_->sphere("pingpong/current_ball", current_ball_pos_, ball_radius_, {0.95f, 0.55f, 0.1f, 0.95f});
        viz_->label("pingpong/current_ball_label",
                    current_ball_pos_ + Eigen::Vector3d(0.0, 0.0, 0.06),
                    "current ball",
                    {0.95f, 0.55f, 0.1f, 0.9f});
    }

    const pingpong::BallState predicted_ball = ball_estimator_.predict(this->state_time);
    if (show_ball_prediction_ && right_racket_balance_active_ && predicted_ball.valid) {
        viz_->traj("pingpong/predicted_ball_trajectory",
                   ball_estimator_.predictHorizon(this->state_time, prediction_horizon_, prediction_dt_),
                   0.004,
                   {0.1f, 0.8f, 1.0f, 0.35f});
    }
    if (one_hand_pingpong_enabled_ && one_hand_pingpong_prediction_valid_) {
        viz_->sphere("pingpong/juggle/contact_target",
                     one_hand_pingpong_contact_ref_,
                     0.012,
                     {1.0f, 0.6f, 0.1f, 0.9f});
        viz_->sphere("pingpong/juggle/apex_target",
                     one_hand_pingpong_apex_ref_,
                     0.014,
                     {0.2f, 0.9f, 1.0f, 0.8f});
        viz_->traj("pingpong/juggle/contact_to_apex",
                   std::vector<Eigen::Vector3d>{
                       one_hand_pingpong_contact_ref_,
                       one_hand_pingpong_apex_ref_},
                   0.003,
                   {0.2f, 0.9f, 1.0f, 0.45f});
    }

    if (robot_data_->fbk.right_pingpong_hit_valid) {
        const Eigen::Vector3d start = robot_data_->fbk.right_pingpong_hit_pos;
        viz_->traj("pingpong/right_racket_normal",
                   std::vector<Eigen::Vector3d>{start, start + 0.08 * robot_data_->fbk.right_pingpong_hit_normal},
                   0.004,
                   {0.2f, 1.0f, 0.35f, 0.85f});
        if (right_racket_balance_active_) {
            viz_->sphere("pingpong/right_racket_ref",
                         right_racket_pos_ref_,
                         0.010,
                         {1.0f, 0.85f, 0.15f, 0.85f});
            viz_->traj("pingpong/right_racket_normal_ref",
                       std::vector<Eigen::Vector3d>{
                           right_racket_pos_ref_,
                           right_racket_pos_ref_ + 0.08 * right_racket_normal_ref_},
                       0.004,
                       {1.0f, 0.85f, 0.15f, 0.75f});
        }
        if (right_racket_balance_active_ && current_ball_valid_) {
            Eigen::Vector3d ball_xy = current_ball_pos_;
            ball_xy.z() = robot_data_->fbk.right_pingpong_hit_pos.z();
            viz_->traj("pingpong/ball_xy_error",
                       std::vector<Eigen::Vector3d>{robot_data_->fbk.right_pingpong_hit_pos, ball_xy},
                       0.005,
                       {1.0f, 0.25f, 0.25f, 0.85f});
        }
    }
    if (robot_data_->fbk.right_hand_pos_valid) {
        viz_->sphere("pingpong/right_hand_model",
                     robot_data_->fbk.right_hand_pos,
                     0.012,
                     {0.1f, 0.45f, 1.0f, 0.8f});
        viz_->sphere("pingpong/right_hand_ref",
                     robot_data_->ctrl.right_hand_pos_ref,
                     0.010,
                     {0.2f, 1.0f, 0.35f, 0.75f});
    }

    if (robot_data_->fbk.upper_body_com_valid) {
        viz_->sphere("pingpong/upper_body_com_current",
                     robot_data_->fbk.upper_body_com,
                     0.018,
                     {1.0f, 0.2f, 0.2f, 0.85f});
        viz_->sphere("pingpong/upper_body_com_ref",
                     robot_data_->ctrl.upper_body_com_ref,
                     0.016,
                     {0.1f, 0.8f, 1.0f, 0.75f});
        viz_->sphere("pingpong/upper_body_com_ref_filtered",
                     robot_data_->ctrl.upper_body_com_ref_filtered,
                     0.014,
                     {0.2f, 1.0f, 0.35f, 0.75f});
        viz_->traj("pingpong/upper_body_com_error",
                   std::vector<Eigen::Vector3d>{
                       robot_data_->fbk.upper_body_com,
                       robot_data_->ctrl.upper_body_com_ref_filtered},
                   0.004,
                   {0.1f, 0.8f, 1.0f, 0.55f});
        viz_->label("pingpong/upper_body_com_label",
                    robot_data_->fbk.upper_body_com + Eigen::Vector3d(0.0, 0.0, 0.05),
                    "upper COM",
                    {1.0f, 1.0f, 1.0f, 0.85f});
    }

    const Eigen::Vector3d cmd_b(
        robot_data_->ctrl.lin_vel_d.x(),
        robot_data_->ctrl.lin_vel_d.y(),
        0.0);
    const double yaw = std::atan2(robot_data_->fbk.R_B(1, 0), robot_data_->fbk.R_B(0, 0));
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    const Eigen::Vector3d cmd_world(
        c * cmd_b.x() - s * cmd_b.y(),
        s * cmd_b.x() + c * cmd_b.y(),
        0.0);

    constexpr double kLinearArrowScale = 0.6;
    const Eigen::Vector3d twist_start = robot_data_->fbk.p_B + Eigen::Vector3d(0.0, 0.0, 0.35);

    if (cmd_b.head<2>().norm() < 1.0e-6) {
        viz_->remove("pingpong/body_twist/lin_cmd");
    } else {
        viz_->arrowVector("pingpong/body_twist/lin_cmd",
                          twist_start,
                          kLinearArrowScale * cmd_world,
                          0.012,
                          {0.0f, 1.0f, 0.0f, 1.0f});
    }

    const Eigen::Vector3d actual_world(
        robot_data_->fbk.pdot_B.x(),
        robot_data_->fbk.pdot_B.y(),
        0.0);
    if (actual_world.head<2>().norm() < 1.0e-6) {
        viz_->remove("pingpong/body_twist/lin_feedback");
    } else {
        viz_->arrowVector("pingpong/body_twist/lin_feedback",
                          twist_start,
                          kLinearArrowScale * actual_world,
                          0.010,
                          {0.0f, 0.25f, 1.0f, 1.0f});
    }

    viz_->frame("pingpong/base_frame",
                robot_data_->fbk.p_B,
                robot_data_->fbk.R_B,
                0.10,
                0.005);
}

template <typename T>
std::string FSM_PingpongTaskState<T>::resolvePolicyPath(const std::string& raw_path,
                                                        const std::string& config_file) const
{
    if (raw_path.empty()) {
        return raw_path;
    }

    const std::filesystem::path candidate(raw_path);
    if (candidate.is_absolute()) {
        return raw_path;
    }

    const std::filesystem::path cfg_path(config_file);
    return std::filesystem::weakly_canonical(cfg_path.parent_path() / candidate).string();
}

template class FSM_PingpongTaskState<double>;
