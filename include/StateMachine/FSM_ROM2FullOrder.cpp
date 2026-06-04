#include "FSM_ROM2FullOrder.hpp"
#include "Controller/Hybrid/decomposed_wbc.hpp"
#include "Utils/MathUtil.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <string>
#include <yaml-cpp/yaml.h>

namespace {
constexpr int kPolicyActionDim = static_cast<int>(g1_reduced_order::num_act_joint);
constexpr double kControlDt = 0.001;
constexpr int kUpperBodyFirstJointIndex = 12;
constexpr std::array<int, 14> kArmJoints = {15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28};
constexpr std::array<int, 3> kTorsoJoints = {12, 13, 14};
constexpr std::array<double, 14> kArmPattern = {0.8, 0.4, 0.5, 1.0, 0.4, 0.3, 0.3,
                                                0.8, -0.4, -0.5, 1.0, -0.4, -0.3, -0.3};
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
constexpr std::array<int, 17> kIkJointIndices = {
    12, 13, 14,      // waist yaw/roll/pitch
    15, 16, 17, 18, 19, 20, 21,  // left shoulder pitch/roll/yaw + elbow
    22, 23, 24, 25, 26, 27, 28   // right shoulder pitch/roll/yaw + elbow
};
constexpr int kFloatingBaseDof = 6;
constexpr int kIkDof = static_cast<int>(kIkJointIndices.size());
constexpr int kIkSolveDof = kFloatingBaseDof + kIkDof;
const Eigen::Vector3d kFallbackTorsoComLocal(0.046665935, 0.003256103, 0.192284379);
const Eigen::Vector3d kVirtualTorsoOrientationLimit(0.52, 0.52, 2.618);
constexpr double kPi = 3.14159265358979323846;
constexpr std::array<double, kIkDof> kIkJointLower = {
    -2.618, -0.52, -0.52,
    -5.75, -5.75, -5.00, -5.60, -5.0, -5.0, -5.0,
    -5.75, -5.75, -5.00, -5.60, -5.0, -5.0, -5.0};
constexpr std::array<double, kIkDof> kIkJointUpper = {
    2.618, 0.52, 0.52,
    5.20, 5.80, 5.00, 5.20, 5.0, 5.0, 5.0,
    5.20, 5.75, 5.00, 5.20, 5.0, 5.0, 5.0};
constexpr std::array<double, kIkDof> kIkJointMobility = {
    1.00, 1.00, 1.00,
    1.00, 1.00, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.00, 1.00, 1.0, 1.0, 1.0, 1.0, 1.0};
constexpr std::array<double, kIkDof> kIkJointMaxStep = {
    0.006, 0.006, 0.006,
    0.006, 0.006, 0.005, 0.004, 0.004, 0.004, 0.004,
    0.006, 0.006, 0.005, 0.004, 0.004, 0.004, 0.004};
constexpr std::array<double, kIkDof> kIkJointMaxTargetError = {
    0.08, 0.08, 0.15, ///// it is very smalll value for now. -> maybe we can make it larger after learned randomized policy
    13.52, 13.52, 13.50, 13.50, 13.50, 13.50, 13.50,
    13.52, 13.52, 13.50, 13.50, 13.50, 13.50, 13.50};

template <typename Derived>
bool allFinite(const Eigen::MatrixBase<Derived>& value)
{
    return value.array().isFinite().all();
}

Eigen::Vector3d bodyRpyFromQuat(const Eigen::Quaterniond& q_raw)
{
    Eigen::Quaterniond q = q_raw;
    if (q.norm() < 1.0e-9) {
        return Eigen::Vector3d::Zero();
    }
    q.normalize();
    const Eigen::Vector3d zyx = q.toRotationMatrix().eulerAngles(2, 1, 0);
    return Eigen::Vector3d(zyx.z(), zyx.y(), zyx.x());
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

Eigen::Vector3d orientationErrorWorld(const Eigen::Quaterniond& q_ref_raw, const Eigen::Quaterniond& q_meas_raw)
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

Eigen::VectorXd limitNorm(const Eigen::VectorXd& value, double max_norm)
{
    if (max_norm <= 0.0) {
        return Eigen::VectorXd::Zero(value.size());
    }
    const double norm = value.norm();
    if (norm <= max_norm || norm <= 1.0e-12) {
        return value;
    }
    return value * (max_norm / norm);
}

Eigen::Vector3d worldXzCircleOffset(double radius, double phase)
{
    return Eigen::Vector3d(
        radius * (std::cos(phase) - 1.0),
        0.0,
        radius * std::sin(phase));
}

Eigen::Vector3d worldXyCircleOffset(double radius, double phase)
{
    return Eigen::Vector3d(
        radius * (std::cos(phase) - 1.0),
        radius * std::sin(phase),
        0.0);
}

Eigen::MatrixXd weightedDampedPseudoInverse(
    const Eigen::MatrixXd& J,
    const Eigen::MatrixXd& mobility,
    double damping)
{
    const int task_dim = static_cast<int>(J.rows());
    const Eigen::MatrixXd task_metric =
        J * mobility * J.transpose() + damping * Eigen::MatrixXd::Identity(task_dim, task_dim);
    return mobility * J.transpose() * task_metric.ldlt().solve(Eigen::MatrixXd::Identity(task_dim, task_dim));
}
}

template <typename T>
FSM_ROM2FullOrderState<T>::FSM_ROM2FullOrderState(RobotData& robot) :
    robot_data_(&robot)
{
    std::cout << "[ FSM_ROM2FullOrderState ] Constructed" << std::endl;
}

template <typename T>
FSM_ROM2FullOrderState<T>::~FSM_ROM2FullOrderState()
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
void FSM_ROM2FullOrderState<T>::onEnter()
{
    std::cout << "[ FSM_ROM2FullOrderState ] OnEnter" << std::endl;

    if (viz_) {
        viz_->clear();
    }

    const std::string config_file = CMAKE_SOURCE_DIR "/config/fsm_RoM2FullOrder_config.yaml";
    readConfig(config_file);
    upper_body_wbc_ = std::make_unique<DecomposedWBC>(kIkDof, kIkDof);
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
    last_pos_err_.setZero();
    last_ori_err_.setZero();
    last_left_hand_err_.setZero();
    last_right_hand_err_.setZero();
    upper_body_com_ref_filtered_.setZero();
    upper_body_com_ref_filter_initialized_ = false;
    left_hand_circle_anchor_.setZero();
    left_hand_circle_initialized_ = false;
    right_hand_circle_anchor_.setZero();
    right_hand_circle_initialized_ = false;
    last_dq_primary_ = Eigen::VectorXd::Zero(kIkDof);
    last_dq_secondary_ = Eigen::VectorXd::Zero(kIkDof);
    last_dq_total_ = Eigen::VectorXd::Zero(kIkDof);
    ik_joint_target_ = Eigen::VectorXd::Zero(kIkDof);

    initializeKinDynModel();
    updateModel();

    robot_data_->ctrl.jpos_d = default_jpos_;
    robot_data_->ctrl.jvel_d.setZero();
    robot_data_->ctrl.torq_d.setZero();
    Joint_Traj_.is_moving_ = false;
    js_started_ = false;
    js_dir_ = 1;
    js_waypoint_idx_ = 0;
    js_waypoint_dir_ = 1;
    js_next_replan_time_ = 0.0;
    jpos_init_ = default_jpos_;
    jpos_ref_ = default_jpos_;
    target_jpos_ = default_jpos_;
    target_jvel_.setZero();
    target_jacc_.setZero();
    robot_data_->ctrl.upper_body_com_ref = robot_data_->fbk.upper_body_com;
    upper_body_com_ref_filtered_ = robot_data_->ctrl.upper_body_com_ref;
    upper_body_com_ref_filter_initialized_ =
        robot_data_->fbk.upper_body_com_valid && allFinite(upper_body_com_ref_filtered_);
    robot_data_->ctrl.upper_body_com_ref_filtered = upper_body_com_ref_filtered_;
    robot_data_->ctrl.upper_body_com_ref_lpf_alpha = upper_body_com_ref_lpf_alpha_;
    robot_data_->ctrl.upper_body_quat_ref = robot_data_->fbk.upper_body_quat;
    robot_data_->ctrl.left_hand_pos_ref = robot_data_->fbk.left_hand_pos;
    if (robot_data_->fbk.left_hand_pos_valid) {
        left_hand_circle_anchor_ = robot_data_->fbk.left_hand_pos;
        left_hand_circle_initialized_ = true;
    }
    robot_data_->ctrl.right_hand_pos_ref = robot_data_->fbk.right_hand_pos;
    if (robot_data_->fbk.right_hand_pos_valid) {
        right_hand_circle_anchor_ = robot_data_->fbk.right_hand_pos;
        right_hand_circle_initialized_ = true;
    }
    for (int i = 0; i < kIkDof; ++i) {
        const int joint = kIkJointIndices[static_cast<size_t>(i)];
        ik_joint_target_(i) = default_jpos_(joint);
    }

    initializeReferenceModel();
    updateJointSpaceCommand();
    updateObservation();
    updateAction();
    applyPolicyAction(clipped_action_);
    if (!js_enable_) {
        applyUpperBodyNullspaceIk(clipped_action_);
    }
    updateJointSpacePlanner();
    updateUppJointPDCtrl();
    updateAppliedActionObservation(clipped_action_);

    this->state_time = 0.0;
}

template <typename T>
Eigen::VectorXd FSM_ROM2FullOrderState<T>::makeObservation() const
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
void FSM_ROM2FullOrderState<T>::updateObservation()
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
void FSM_ROM2FullOrderState<T>::updateAction()
{
    clipped_action_.setZero();
    if (!policy_.isLoaded()) {
        raw_action_ = last_good_raw_action_;
        return;
    }

    const Eigen::VectorXd policy_out = policy_.forward(obs_);
    if (policy_out.size() <= 0 || !allFinite(policy_out)) {
        std::cerr << "[ FSM_ROM2FullOrderState ] Bad policy output; reusing last finite action." << std::endl;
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
void FSM_ROM2FullOrderState<T>::applyPolicyAction(const Eigen::VectorXd& action)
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
void FSM_ROM2FullOrderState<T>::updateJointSpaceCommand()
{
    if (!js_enable_) return;

    const double t = kControlDt * loop_count_;
    robot_data_->ctrl.lin_vel_d.x() = (js_locomotion_ && t < js_locomotion_duration_) ? js_forward_vx_ : 0.0;
    robot_data_->ctrl.lin_vel_d.y() = 0.0;
    robot_data_->ctrl.ang_vel_d.z() = 0.0;
}

template <typename T>
void FSM_ROM2FullOrderState<T>::updateJointSpacePlanner()
{
    if (!js_enable_) return;

    const double t = kControlDt * loop_count_;

    if (!js_started_ || t >= js_next_replan_time_) {
        jpos_init_ = robot_data_->fbk.jpos.template cast<T>();
        jpos_ref_ = default_jpos_;
        if (js_sequence_mode_ && !js_waypoints_.empty()) {
            jpos_ref_ = js_waypoints_[static_cast<size_t>(js_waypoint_idx_)];
            if (js_waypoints_.size() > 1) {
                if (js_waypoint_idx_ == static_cast<int>(js_waypoints_.size()) - 1) js_waypoint_dir_ = -1;
                if (js_waypoint_idx_ == 0) js_waypoint_dir_ = 1;
                js_waypoint_idx_ += js_waypoint_dir_;
            }
        } else {
            for (int i = 0; i < static_cast<int>(kArmJoints.size()); ++i) {
                jpos_ref_(kArmJoints[static_cast<size_t>(i)]) +=
                    static_cast<T>(js_dir_ * js_amp_ * kArmPattern[static_cast<size_t>(i)]);
            }
        }
        Joint_Traj_.is_moving_ = false;
        if (Joint_Traj_.is_moving_ == false) {
            std::cout << "[ FSM_ROM2FullOrderState ][ JointSpace ] Set arm target" << std::endl;
            Joint_Traj_.setTargetPosition(jpos_init_, jpos_ref_, static_cast<T>(js_move_time_), static_cast<T>(kControlDt), QUINTIC);
        }
        js_started_ = true;
        js_dir_ *= -1;
        js_next_replan_time_ = t + std::max(kControlDt, js_move_time_);
    }

    Joint_Traj_.computeTraj(target_jpos_, target_jvel_, target_jacc_);
    for (const int j : kArmJoints) {
        robot_data_->ctrl.jpos_d(j) = target_jpos_(j);
        robot_data_->ctrl.jvel_d(j) = target_jvel_(j);
    }
    if (js_task_b_) {
        for (const int j : kTorsoJoints) {
            robot_data_->ctrl.jpos_d(j) = js_sequence_mode_ ? target_jpos_(j) : default_jpos_(j);
            robot_data_->ctrl.jvel_d(j) = js_sequence_mode_ ? target_jvel_(j) : 0.0;
        }
    }
}

template <typename T>
void FSM_ROM2FullOrderState<T>::updateUppJointPDCtrl()
{
    if (!js_enable_) return;

    const double kp = js_high_gain_ ? js_kp_high_ : js_kp_low_;
    const double kd = js_high_gain_ ? js_kd_high_ : js_kd_low_;
    for (const int j : kArmJoints) {
        robot_data_->param.Kp(j) = kp;
        robot_data_->param.Kd(j) = kd;
    }
    if (js_task_b_) {
        for (const int j : kTorsoJoints) {
            robot_data_->param.Kp(j) = kp;
            robot_data_->param.Kd(j) = kd;
        }
    }
}

template <typename T>
bool FSM_ROM2FullOrderState<T>::initializeKinDynModel()
{
    kin_dyn_ready_ = false;
    try {
        const std::string urdf_path =
            std::string(CMAKE_SOURCE_DIR) + "/" + std::string(g1::model_urdf);
        robot_model_ = std::make_unique<RobotModel<T>>(urdf_path);

        const pinocchio::Model& model = robot_model_->getModel();
        if (model.nq != robot_data_->fbk.qpos.size() || model.nv != robot_data_->fbk.qvel.size()) {
            std::cerr << "[ FSM_ROM2FullOrderState ] Pinocchio model size mismatch: nq/nv="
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
        std::cerr << "[ FSM_ROM2FullOrderState ] Failed to initialize Pinocchio RobotModel: "
                  << e.what() << std::endl;
        robot_model_.reset();
        kin_dyn_ready_ = false;
    }

    return kin_dyn_ready_;
}

template <typename T>
bool FSM_ROM2FullOrderState<T>::initializeReferenceModel()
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
        std::cerr << "[ FSM_ROM2FullOrderState ] Failed to load reduced reference model: "
                  << error << std::endl;
        return false;
    }

    ref_data_ = mj_makeData(ref_model_);
    if (!ref_data_) {
        std::cerr << "[ FSM_ROM2FullOrderState ] Failed to allocate reference mjData." << std::endl;
        mj_deleteModel(ref_model_);
        ref_model_ = nullptr;
        return false;
    }

    ref_torso_body_id_ = mj_name2id(
        ref_model_,
        mjOBJ_BODY,
        std::string(g1_reduced_order::reference_body).c_str());
    if (ref_torso_body_id_ < 0) {
        std::cerr << "[ FSM_ROM2FullOrderState ] Reference torso body not found: "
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
            std::cerr << "[ FSM_ROM2FullOrderState ] Reference joint not found: "
                      << kReferenceActionJointNames[static_cast<size_t>(slot)] << std::endl;
            ok = false;
            continue;
        }
        ref_action_qpos_addr_[static_cast<size_t>(slot)] = ref_model_->jnt_qposadr[joint_id];
    }

    return ok;
}

template <typename T>
bool FSM_ROM2FullOrderState<T>::updateReferenceFromAction(const Eigen::VectorXd& action)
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
void FSM_ROM2FullOrderState<T>::applyUpperBodyNullspaceIk(const Eigen::VectorXd& action)
{
    if (!upper_body_ik_enabled_ ||
        !robot_data_->fbk.upper_body_com_valid ||
        !robot_data_->fbk.upper_body_ori_valid) {
        robot_data_->ctrl.upper_body_com_ref = robot_data_->fbk.upper_body_com;
        upper_body_com_ref_filtered_ = robot_data_->ctrl.upper_body_com_ref;
        upper_body_com_ref_filter_initialized_ = allFinite(upper_body_com_ref_filtered_);
        robot_data_->ctrl.upper_body_com_ref_filtered = upper_body_com_ref_filtered_;
        robot_data_->ctrl.upper_body_com_ref_lpf_alpha = upper_body_com_ref_lpf_alpha_;
        robot_data_->ctrl.upper_body_quat_ref = robot_data_->fbk.upper_body_quat;
        robot_data_->ctrl.left_hand_pos_ref = robot_data_->fbk.left_hand_pos;
        robot_data_->ctrl.right_hand_pos_ref = robot_data_->fbk.right_hand_pos;
        return;
    }

    Eigen::Quaterniond base_q = robot_data_->fbk.quat_B;
    if (base_q.norm() < 1.0e-9) {
        base_q = Eigen::Quaterniond::Identity();
    } else {
        base_q.normalize();
    }

    if (!updateReferenceFromAction(action)) {
        robot_data_->ctrl.upper_body_com_ref = robot_data_->fbk.p_B + yawOnlyQuaternion(base_q) * kFallbackTorsoComLocal;
        robot_data_->ctrl.upper_body_quat_ref = yawOnlyQuaternion(base_q);
    }

    Eigen::MatrixXd J_com(3, kIkSolveDof);
    Eigen::MatrixXd J_ori(3, kIkSolveDof);
    Eigen::MatrixXd J_left_hand(3, kIkSolveDof);
    Eigen::MatrixXd J_right_hand(3, kIkSolveDof);
    Eigen::VectorXd q_ik = Eigen::VectorXd::Zero(kIkDof);
    Eigen::VectorXd q_default_ik = Eigen::VectorXd::Zero(kIkDof);
    Eigen::VectorXd qvel_solve = Eigen::VectorXd::Zero(kIkSolveDof);
    J_com.leftCols(kFloatingBaseDof) =
        robot_model_->J_upper_body_com_.leftCols(kFloatingBaseDof);
    J_ori.leftCols(kFloatingBaseDof) =
        robot_model_->J_upper_body_ori_.leftCols(kFloatingBaseDof);
    J_left_hand.leftCols(kFloatingBaseDof) =
        robot_model_->J_left_hand_pos_.leftCols(kFloatingBaseDof);
    J_right_hand.leftCols(kFloatingBaseDof) =
        robot_model_->J_right_hand_pos_.leftCols(kFloatingBaseDof);
    qvel_solve.head(kFloatingBaseDof) = robot_model_->xidot_.head(kFloatingBaseDof);
    for (int i = 0; i < kIkDof; ++i) {
        const int joint = kIkJointIndices[static_cast<size_t>(i)];
        J_com.col(kFloatingBaseDof + i) = robot_model_->J_upper_body_com_.col(joint + kFloatingBaseDof);
        J_ori.col(kFloatingBaseDof + i) = robot_model_->J_upper_body_ori_.col(joint + kFloatingBaseDof);
        J_left_hand.col(kFloatingBaseDof + i) = robot_model_->J_left_hand_pos_.col(joint + kFloatingBaseDof);
        J_right_hand.col(kFloatingBaseDof + i) = robot_model_->J_right_hand_pos_.col(joint + kFloatingBaseDof);
        q_ik(i) = robot_data_->fbk.jpos(joint);
        q_default_ik(i) = default_jpos_(joint);
        qvel_solve(kFloatingBaseDof + i) = robot_model_->xidot_(joint + kFloatingBaseDof);
    }

    if (!upper_body_com_ref_filter_initialized_ || !allFinite(upper_body_com_ref_filtered_)) {
        upper_body_com_ref_filtered_ = robot_data_->ctrl.upper_body_com_ref;
        upper_body_com_ref_filter_initialized_ = true;
    } else {
        upper_body_com_ref_filtered_ = LowPassFilter(
            robot_data_->ctrl.upper_body_com_ref,
            upper_body_com_ref_filtered_,
            upper_body_com_ref_lpf_alpha_);
    }
    robot_data_->ctrl.upper_body_com_ref_filtered = upper_body_com_ref_filtered_;
    robot_data_->ctrl.upper_body_com_ref_lpf_alpha = upper_body_com_ref_lpf_alpha_;

    const Eigen::Vector3d pos_err =
        upper_body_com_gain_ * (upper_body_com_ref_filtered_ - robot_data_->fbk.upper_body_com);
    const Eigen::Vector3d ori_err =
        upper_body_orientation_gain_ * orientationErrorWorld(
            robot_data_->ctrl.upper_body_quat_ref,
            robot_data_->fbk.upper_body_quat);
    last_pos_err_ = pos_err;
    last_ori_err_ = ori_err;

    Eigen::Quaterniond q_ref = robot_data_->ctrl.upper_body_quat_ref;
    if (q_ref.norm() < 1.0e-9) {
        q_ref = Eigen::Quaterniond::Identity();
    } else {
        q_ref.normalize();
    }
    const Eigen::Vector3d roll_axis_world = q_ref * Eigen::Vector3d::UnitX();
    const Eigen::Vector3d pitch_axis_world = q_ref * Eigen::Vector3d::UnitY();
    const Eigen::Vector3d yaw_axis_world = q_ref * Eigen::Vector3d::UnitZ();

    Eigen::MatrixXd mobility = Eigen::MatrixXd::Zero(kIkSolveDof, kIkSolveDof);
    for (int i = 0; i < kIkDof; ++i) {
        mobility(kFloatingBaseDof + i, kFloatingBaseDof + i) = kIkJointMobility[static_cast<size_t>(i)];
    }

    auto solveTask = [&](const Eigen::MatrixXd& J_task,
                         const Eigen::VectorXd& err_task,
                         const Eigen::VectorXd& dq_current,
                         const Eigen::MatrixXd& N_current,
                         const Eigen::MatrixXd& task_mobility) {
        const Eigen::MatrixXd J_task_N = J_task * N_current;
        const Eigen::MatrixXd J_task_N_pinv =
            weightedDampedPseudoInverse(J_task_N, task_mobility, upper_body_ik_damping_);
        const Eigen::VectorXd residual = (err_task - J_task * dq_current).eval();
        const Eigen::MatrixXd projected_pinv = (N_current * J_task_N_pinv).eval();
        return (projected_pinv * residual).eval();
    };

    auto updateNullspace = [&](const Eigen::MatrixXd& J_task,
                               const Eigen::MatrixXd& N_current,
                               const Eigen::MatrixXd& task_mobility) {
        const Eigen::MatrixXd J_task_N = J_task * N_current;
        const Eigen::MatrixXd J_task_N_pinv =
            weightedDampedPseudoInverse(J_task_N, task_mobility, upper_body_ik_damping_);
        const Eigen::MatrixXd task_projector =
            (Eigen::MatrixXd::Identity(kIkSolveDof, kIkSolveDof) - (J_task_N_pinv * J_task_N).eval()).eval();
        return (N_current * task_projector).eval();
    };

    auto controlledVelocity = [&](const Eigen::MatrixXd& J_task,
                                  const Eigen::MatrixXd& task_mobility) {
        Eigen::VectorXd vel = Eigen::VectorXd::Zero(J_task.rows());
        for (int i = 0; i < kIkSolveDof; ++i) {
            if (task_mobility(i, i) > 1.0e-12) {
                vel.noalias() += J_task.col(i) * qvel_solve(i);
            }
        }
        return vel;
    };

    auto compensateUncontrolledVelocity = [&](const Eigen::MatrixXd& J_task,
                                              const Eigen::VectorXd& desired_task_vel,
                                              const Eigen::MatrixXd& task_mobility) {
        return (desired_task_vel - (J_task * qvel_solve - controlledVelocity(J_task, task_mobility))).eval();
    };

    const Eigen::MatrixXd I_ik = Eigen::MatrixXd::Identity(kIkSolveDof, kIkSolveDof);
    const Eigen::VectorXd dq_zero = Eigen::VectorXd::Zero(kIkSolveDof);

    // Task priority: torso pitch -> upper-body CoM -> torso roll/yaw -> hands -> posture.
    Eigen::MatrixXd J_pitch(1, kIkSolveDof);
    J_pitch.row(0) = pitch_axis_world.transpose() * J_ori;
    Eigen::VectorXd pitch_err(1);
    pitch_err << pitch_axis_world.dot(ori_err);
    pitch_err = compensateUncontrolledVelocity(J_pitch, pitch_err, mobility);

    const Eigen::VectorXd dq_pitch = solveTask(J_pitch, pitch_err, dq_zero, I_ik, mobility);
    const Eigen::MatrixXd N_pitch = updateNullspace(J_pitch, I_ik, mobility);

    const Eigen::VectorXd com_err = compensateUncontrolledVelocity(J_com, pos_err, mobility);
    const Eigen::VectorXd dq_com = solveTask(J_com, com_err, dq_pitch, N_pitch, mobility);
    const Eigen::MatrixXd N_com = updateNullspace(J_com, N_pitch, mobility);

    Eigen::MatrixXd J_roll_yaw(2, kIkSolveDof);
    J_roll_yaw.row(0) = roll_axis_world.transpose() * J_ori;
    J_roll_yaw.row(1) = yaw_axis_world.transpose() * J_ori;
    Eigen::VectorXd roll_yaw_err(2);
    roll_yaw_err << roll_axis_world.dot(ori_err), yaw_axis_world.dot(ori_err);
    roll_yaw_err = compensateUncontrolledVelocity(J_roll_yaw, roll_yaw_err, mobility);

    const Eigen::VectorXd dq_pitch_com = dq_pitch + dq_com;
    const Eigen::VectorXd dq_roll_yaw = solveTask(J_roll_yaw, roll_yaw_err, dq_pitch_com, N_com, mobility);
    const Eigen::MatrixXd N_roll_yaw = updateNullspace(J_roll_yaw, N_com, mobility);

    Eigen::VectorXd dq_hands = Eigen::VectorXd::Zero(kIkSolveDof);
    Eigen::MatrixXd N_hands = N_roll_yaw;
    last_left_hand_err_.setZero();
    last_right_hand_err_.setZero();
    const bool use_left_hand_task = left_hand_task_enabled_ && robot_data_->fbk.left_hand_pos_valid;
    const bool use_right_hand_task = right_hand_task_enabled_ && robot_data_->fbk.right_hand_pos_valid;
    int hand_task_rows = 0;
    if (use_left_hand_task) {
        if (!left_hand_circle_initialized_ || !allFinite(left_hand_circle_anchor_)) {
            left_hand_circle_anchor_ = robot_data_->fbk.left_hand_pos;
            left_hand_circle_initialized_ = true;
        }
        const double phase =
            2.0 * kPi * left_hand_circle_frequency_ * left_hand_circle_dt_ * static_cast<double>(loop_count_);
        robot_data_->ctrl.left_hand_pos_ref =
            left_hand_circle_anchor_ + worldXyCircleOffset(left_hand_circle_radius_, phase);
        last_left_hand_err_ =
            left_hand_task_gain_ * (robot_data_->ctrl.left_hand_pos_ref - robot_data_->fbk.left_hand_pos);
        hand_task_rows += 3;
    } else {
        robot_data_->ctrl.left_hand_pos_ref = robot_data_->fbk.left_hand_pos;
    }

    if (use_right_hand_task) {
        if (!right_hand_circle_initialized_ || !allFinite(right_hand_circle_anchor_)) {
            right_hand_circle_anchor_ = robot_data_->fbk.right_hand_pos;
            right_hand_circle_initialized_ = true;
        }
        const double phase =
            2.0 * kPi * right_hand_circle_frequency_ * right_hand_circle_dt_ * static_cast<double>(loop_count_);
        robot_data_->ctrl.right_hand_pos_ref =
            right_hand_circle_anchor_ + worldXzCircleOffset(right_hand_circle_radius_, phase);
        last_right_hand_err_ =
            right_hand_task_gain_ * (robot_data_->ctrl.right_hand_pos_ref - robot_data_->fbk.right_hand_pos);
        hand_task_rows += 3;
    } else {
        robot_data_->ctrl.right_hand_pos_ref = robot_data_->fbk.right_hand_pos;
    }

    if (hand_task_rows > 0) {
        Eigen::MatrixXd J_hands(hand_task_rows, kIkSolveDof);
        Eigen::VectorXd hand_err(hand_task_rows);
        int row = 0;
        if (use_left_hand_task) {
            J_hands.block(row, 0, 3, kIkSolveDof) = J_left_hand;
            hand_err.segment<3>(row) = last_left_hand_err_;
            row += 3;
        }
        if (use_right_hand_task) {
            J_hands.block(row, 0, 3, kIkSolveDof) = J_right_hand;
            hand_err.segment<3>(row) = last_right_hand_err_;
        }

        hand_err = compensateUncontrolledVelocity(J_hands, hand_err, mobility);
        row = 0;
        if (use_left_hand_task) {
            last_left_hand_err_ = hand_err.segment<3>(row);
            row += 3;
        }
        if (use_right_hand_task) {
            last_right_hand_err_ = hand_err.segment<3>(row);
        }

        dq_hands = solveTask(J_hands, hand_err, dq_pitch_com + dq_roll_yaw, N_roll_yaw, mobility);
        N_hands = updateNullspace(J_hands, N_roll_yaw, mobility);
    }

    Eigen::VectorXd dq_posture = Eigen::VectorXd::Zero(kIkSolveDof);
    if (upper_body_posture_gain_ > 0.0) {
        Eigen::VectorXd posture_cmd = Eigen::VectorXd::Zero(kIkSolveDof);
        posture_cmd.segment(kFloatingBaseDof, kIkDof) =
            upper_body_posture_gain_ * (q_default_ik - q_ik);
        dq_posture = N_hands * posture_cmd;
    }

    const Eigen::VectorXd dq_primary = dq_pitch + dq_com;
    const Eigen::VectorXd dq_secondary = dq_roll_yaw + dq_hands + dq_posture;
    const Eigen::VectorXd dq_total_solve = dq_primary + dq_secondary;

    // solveTask returns joint velocities; integrate the controllable upper-body part once.
    Eigen::VectorXd dq_limited =
        limitNorm(kControlDt * dq_total_solve.segment(kFloatingBaseDof, kIkDof), upper_body_max_delta_norm_);
    for (int i = 0; i < kIkDof; ++i) {
        dq_limited(i) = std::clamp(
            dq_limited(i),
            -kIkJointMaxStep[static_cast<size_t>(i)],
            kIkJointMaxStep[static_cast<size_t>(i)]);
    }

    const Eigen::VectorXd dq = dq_limited;

    Eigen::VectorXd q_target_ik = ik_joint_target_;
    if (q_target_ik.size() != kIkDof || !allFinite(q_target_ik)) {
        q_target_ik = q_ik;
        std::cout << "[ FSM_ROM2FullOrderState ] Warning: Invalid IK joint target; resetting to current position." << std::endl;
    }
    q_target_ik += dq;

    last_dq_primary_ = kControlDt * dq_primary.segment(kFloatingBaseDof, kIkDof);
    last_dq_secondary_ = kControlDt * dq_secondary.segment(kFloatingBaseDof, kIkDof);
    last_dq_total_ = dq;
    ik_joint_target_ = q_target_ik;
    for (int i = 0; i < kIkDof; ++i) {
        ik_joint_target_(i) = std::clamp(
            q_target_ik(i),
            q_ik(i) - kIkJointMaxTargetError[static_cast<size_t>(i)],
            q_ik(i) + kIkJointMaxTargetError[static_cast<size_t>(i)]);
        ik_joint_target_(i) = std::clamp(
            ik_joint_target_(i),
            kIkJointLower[static_cast<size_t>(i)],
            kIkJointUpper[static_cast<size_t>(i)]);
        const int joint = kIkJointIndices[static_cast<size_t>(i)];
        robot_data_->ctrl.jpos_d(joint) = ik_joint_target_(i);
    }
}

template <typename T>
void FSM_ROM2FullOrderState<T>::applyUpperBodyWbcTorque()
{
    if (!upper_body_wbc_enabled_ || !upper_body_wbc_ || !kin_dyn_ready_ || !robot_model_) {
        return;
    }
    if (robot_model_->M_mat_.rows() != robot_model_->nv_ ||
        robot_model_->M_mat_.cols() != robot_model_->nv_ ||
        robot_model_->nle_.size() != robot_model_->nv_) {
        return;
    }

    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(kIkDof, kIkDof);
    Eigen::VectorXd h = Eigen::VectorXd::Zero(kIkDof);
    Eigen::VectorXd qdot = Eigen::VectorXd::Zero(kIkDof);
    Eigen::VectorXd qddot_ref = Eigen::VectorXd::Zero(kIkDof);
    for (int i = 0; i < kIkDof; ++i) {
        const int joint_i = kIkJointIndices[static_cast<size_t>(i)];
        const int vi = joint_i + kFloatingBaseDof;
        h(i) = robot_model_->nle_(vi);
        qdot(i) = robot_model_->xidot_(vi);
        qddot_ref(i) =
            upper_body_wbc_posture_kp_ * (default_jpos_(joint_i) - robot_data_->fbk.jpos(joint_i))
            - upper_body_wbc_posture_kd_ * qdot(i);
        for (int j = 0; j < kIkDof; ++j) {
            const int joint_j = kIkJointIndices[static_cast<size_t>(j)];
            M(i, j) = robot_model_->M_mat_(vi, joint_j + kFloatingBaseDof);
        }
    }

    constexpr int kMaxTaskRows = 1 + 3 + 2 + 3 + 3;
    Eigen::MatrixXd J_task = Eigen::MatrixXd::Zero(kMaxTaskRows, kIkDof);
    Eigen::VectorXd xddot_d = Eigen::VectorXd::Zero(kMaxTaskRows);
    int task_row = 0;

    auto appendTask = [&](const Eigen::MatrixXd& J,
                          const Eigen::VectorXd& xddot,
                          double scale) {
        if (J.rows() == 0 || scale <= 0.0) {
            return;
        }
        const int rows = static_cast<int>(J.rows());
        J_task.block(task_row, 0, rows, kIkDof) = scale * J;
        xddot_d.segment(task_row, rows) = scale * xddot;
        task_row += rows;
    };

    auto upperColumns = [&](const Eigen::MatrixXd& J_full) {
        Eigen::MatrixXd J_upper(J_full.rows(), kIkDof);
        for (int i = 0; i < kIkDof; ++i) {
            const int joint = kIkJointIndices[static_cast<size_t>(i)];
            J_upper.col(i) = J_full.col(joint + kFloatingBaseDof);
        }
        return J_upper;
    };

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

    Eigen::MatrixXd J_pitch(1, kIkDof);
    J_pitch.row(0) = pitch_axis_world.transpose() * J_ori_upper;
    Eigen::VectorXd pitch_xddot(1);
    pitch_xddot << upper_body_wbc_ori_kp_ * pitch_axis_world.dot(ori_err)
                   - upper_body_wbc_ori_kd_ * pitch_axis_world.dot(ori_vel);
    appendTask(J_pitch, pitch_xddot, 1.0);

    const Eigen::MatrixXd J_com_upper = upperColumns(robot_model_->J_upper_body_com_);
    const Eigen::Vector3d com_xddot =
        upper_body_wbc_com_kp_ * (upper_body_com_ref_filtered_ - robot_data_->fbk.upper_body_com)
        - upper_body_wbc_com_kd_ * robot_data_->fbk.upper_body_com_vel;
    appendTask(J_com_upper, com_xddot, 1.0);

    Eigen::MatrixXd J_roll_yaw(2, kIkDof);
    J_roll_yaw.row(0) = roll_axis_world.transpose() * J_ori_upper;
    J_roll_yaw.row(1) = yaw_axis_world.transpose() * J_ori_upper;
    Eigen::VectorXd roll_yaw_xddot(2);
    roll_yaw_xddot << upper_body_wbc_ori_kp_ * roll_axis_world.dot(ori_err)
                       - upper_body_wbc_ori_kd_ * roll_axis_world.dot(ori_vel),
                      upper_body_wbc_ori_kp_ * yaw_axis_world.dot(ori_err)
                       - upper_body_wbc_ori_kd_ * yaw_axis_world.dot(ori_vel);
    appendTask(J_roll_yaw, roll_yaw_xddot, 1.0);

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

    Eigen::MatrixXd J_used = J_task.topRows(task_row);
    Eigen::VectorXd xddot_used = xddot_d.head(task_row);
    Eigen::MatrixXd Jdot_used = Eigen::MatrixXd::Zero(task_row, kIkDof);

    if (!allFinite(M) || !allFinite(h) || !allFinite(qdot) ||
        !allFinite(qddot_ref) || !allFinite(J_used) || !allFinite(xddot_used)) {
        return;
    }

    const DecomposedWBC::Solution solution =
        upper_body_wbc_->solve(M, h, J_used, Jdot_used, qdot, xddot_used, qddot_ref);
    if (!solution.solved || !allFinite(solution.tau)) {
        return;
    }

    for (int i = 0; i < kIkDof; ++i) {
        const int joint = kIkJointIndices[static_cast<size_t>(i)];
        robot_data_->ctrl.torq_d(joint) = solution.tau(i);
        // robot_data_->ctrl.jpos_d(joint) = robot_data_->fbk.jpos(joint);
        // robot_data_->ctrl.jvel_d(joint) = robot_data_->fbk.jvel(joint);
    }
}
template <typename T>
void FSM_ROM2FullOrderState<T>::applyBodyTwistCommand(const Eigen::VectorXd& action)
{
    (void)action;

    if (!robot_data_) {
        return;
    }

    static const FSM_ROM2FullOrderState<T>* owner = nullptr;
    static bool target_initialized = false;
    static Eigen::Vector3d target_pos_w = Eigen::Vector3d::Zero();
    static double target_yaw_w = 0.0;

    auto wrapToPi = [](double x) {
        return std::atan2(std::sin(x), std::cos(x));
    };

    auto yawFromQuat = [](const Eigen::Quaterniond& q_raw) {
        Eigen::Quaterniond q = q_raw;
        if (q.norm() < 1.0e-9) {
            return 0.0;
        }
        q.normalize();
        const Eigen::Matrix3d R = q.toRotationMatrix();
        return std::atan2(R(1, 0), R(0, 0));
    };

    const Eigen::Vector3d pos_w = robot_data_->fbk.p_B;
    const Eigen::Vector3d vel_w = robot_data_->fbk.pdot_B;
    const double yaw_w = yawFromQuat(robot_data_->fbk.quat_B);

    if (!allFinite(pos_w) || !allFinite(vel_w) || !std::isfinite(yaw_w)) {
        robot_data_->ctrl.lin_vel_d.setZero();
        robot_data_->ctrl.ang_vel_d.setZero();
        return;
    }

    // First call after entering this state: hold current world pose.
    if (owner != this || !target_initialized || this->state_time <= 1.0e-9) {
        owner = this;
        target_initialized = true;
        target_pos_w = pos_w;
        target_yaw_w = yaw_w;
    }

    constexpr double kPosKp = 1.0;
    constexpr double kVelKd = 0.25;
    constexpr double kYawKp = 1.5;
    constexpr double kYawKd = 0.20;

    constexpr double kMaxLinVel = 0.35;
    constexpr double kMaxYawRate = 0.8;

    constexpr double kPosDeadband = 0.015;
    constexpr double kYawDeadband = 0.03;

    Eigen::Vector2d pos_err_w = target_pos_w.head<2>() - pos_w.head<2>();
    const Eigen::Vector2d vel_xy_w = vel_w.head<2>();

    if (pos_err_w.norm() < kPosDeadband) {
        pos_err_w.setZero();
    }

    Eigen::Vector2d lin_cmd_w = kPosKp * pos_err_w - kVelKd * vel_xy_w;

    const double lin_norm = lin_cmd_w.norm();
    if (lin_norm > kMaxLinVel && lin_norm > 1.0e-9) {
        lin_cmd_w *= kMaxLinVel / lin_norm;
    }

    double yaw_err = wrapToPi(target_yaw_w - yaw_w);
    if (std::abs(yaw_err) < kYawDeadband) {
        yaw_err = 0.0;
    }

    const double yaw_rate_w = robot_data_->fbk.omega_B.z();
    double wz_cmd = kYawKp * yaw_err - kYawKd * yaw_rate_w;
    wz_cmd = std::clamp(wz_cmd, -kMaxYawRate, kMaxYawRate);

    // Policy command is body-frame linear velocity.
    const double c = std::cos(yaw_w);
    const double s = std::sin(yaw_w);

    Eigen::Vector2d lin_cmd_b;
    lin_cmd_b.x() =  c * lin_cmd_w.x() + s * lin_cmd_w.y();
    lin_cmd_b.y() = -s * lin_cmd_w.x() + c * lin_cmd_w.y();

    robot_data_->ctrl.lin_vel_d.x() = lin_cmd_b.x();
    robot_data_->ctrl.lin_vel_d.y() = lin_cmd_b.y();
    robot_data_->ctrl.lin_vel_d.z() = 0.0;

    robot_data_->ctrl.ang_vel_d.x() = 0.0;
    robot_data_->ctrl.ang_vel_d.y() = 0.0;
    robot_data_->ctrl.ang_vel_d.z() = wz_cmd;
}

template <typename T>
void FSM_ROM2FullOrderState<T>::updateAppliedActionObservation(const Eigen::VectorXd& action)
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
void FSM_ROM2FullOrderState<T>::updateCommand()
{
    updateJointSpaceCommand();
    // applyBodyTwistCommand(clipped_action_);
    if (loop_count_ % std::max(1, robot_data_->policy.policy_decimation) == 0) {
        updateObservation();
        updateAction();
    }

    applyPolicyAction(clipped_action_);
    if (!js_enable_) {
        applyUpperBodyNullspaceIk(clipped_action_);
    }
    if (state_time > 4.0)
    {
        updateJointSpaceCommand();
        updateJointSpacePlanner();
        updateUppJointPDCtrl();
    }
    updateAppliedActionObservation(clipped_action_);
    maybePrintDebug();

    robot_data_->ctrl.torq_d =
        robot_data_->param.Kp.asDiagonal() * (robot_data_->ctrl.jpos_d - robot_data_->fbk.jpos)
        + robot_data_->param.Kd.asDiagonal() * (robot_data_->ctrl.jvel_d - robot_data_->fbk.jvel);

    for (int i = kUpperBodyFirstJointIndex; i < robot_data_->ctrl.torq_d.size(); ++i) {
        robot_data_->ctrl.torq_d(i) += robot_data_->fbk.gravity_torq(i);
    }
    applyUpperBodyWbcTorque();
    ++loop_count_;
}

template <typename T>
void FSM_ROM2FullOrderState<T>::runNominal()
{
    updateModel();
    updateCommand();
    updateVisualization();

    this->state_time += 0.001;
}

template <typename T>
void FSM_ROM2FullOrderState<T>::setVisualizer(mujoco::TrajVizUtil* visualizer)
{
    viz_ = visualizer;
}

template <typename T>
void FSM_ROM2FullOrderState<T>::updateModel()
{
    robot_data_->fbk.upper_body_com_valid = false;
    robot_data_->fbk.upper_body_ori_valid = false;
    robot_data_->fbk.upper_body_com_jac.setZero();
    robot_data_->fbk.upper_body_ori_jac.setZero();
    robot_data_->fbk.upper_body_com_vel.setZero();
    robot_data_->fbk.left_hand_pos.setZero();
    robot_data_->fbk.left_hand_vel.setZero();
    robot_data_->fbk.left_hand_pos_jac.setZero();
    robot_data_->fbk.left_hand_pos_valid = false;
    robot_data_->fbk.right_hand_pos.setZero();
    robot_data_->fbk.right_hand_vel.setZero();
    robot_data_->fbk.right_hand_pos_jac.setZero();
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
    robot_data_->fbk.upper_body_quat = robot_model_->upper_body_quat_.template cast<double>();
    robot_data_->fbk.left_hand_pos = robot_model_->left_hand_pos_;
    robot_data_->fbk.left_hand_vel = robot_model_->left_hand_vel_;
    robot_data_->fbk.right_hand_pos = robot_model_->right_hand_pos_;
    robot_data_->fbk.right_hand_vel = robot_model_->right_hand_vel_;

    for (int i = 0; i < num_act_joint; ++i) {
        robot_data_->fbk.upper_body_com_jac.col(i) = robot_model_->J_upper_body_com_.col(i + 6);
        robot_data_->fbk.upper_body_ori_jac.col(i) = robot_model_->J_upper_body_ori_.col(i + 6);
        robot_data_->fbk.left_hand_pos_jac.col(i) = robot_model_->J_left_hand_pos_.col(i + 6);
        robot_data_->fbk.right_hand_pos_jac.col(i) = robot_model_->J_right_hand_pos_.col(i + 6);
        robot_data_->fbk.gravity_torq(i) = robot_model_->gravity_torq_(i + 6);
    }

    robot_data_->fbk.upper_body_com_valid = true;
    robot_data_->fbk.upper_body_ori_valid = true;
    robot_data_->fbk.left_hand_pos_valid = robot_model_->left_hand_kin_ready_;
    robot_data_->fbk.right_hand_pos_valid = robot_model_->right_hand_kin_ready_;
}

template <typename T>
void FSM_ROM2FullOrderState<T>::updateVisualization()
{
    if (!viz_) return;

    viz_->sphere("ROM2Full/base",
        robot_data_->fbk.p_B,
        0.035, {0.3f, 0.0f, 0.3f, 0.8f}
    );
    viz_->sphere("ROM2Full/upper_com",
        robot_data_->fbk.upper_body_com,
        0.025, {0.0f, 0.2f, 1.0f, 0.8f}
    );
    viz_->sphere("ROM2Full/upper_com_ref",
        robot_data_->ctrl.upper_body_com_ref,
        0.025, {1.0f, 0.1f, 0.0f, 0.8f}
    );
    viz_->sphere("ROM2Full/upper_com_ref_filtered",
        robot_data_->ctrl.upper_body_com_ref_filtered,
        0.022, {1.0f, 0.8f, 0.0f, 0.8f}
    );
    viz_->line("ROM2Full/upper_com_error",
        robot_data_->fbk.upper_body_com,
        robot_data_->ctrl.upper_body_com_ref,
        0.006, {1.0f, 0.4f, 0.0f, 0.7f}
    );
    viz_->line("ROM2Full/upper_com_filtered_error",
        robot_data_->fbk.upper_body_com,
        robot_data_->ctrl.upper_body_com_ref_filtered,
        0.004, {1.0f, 0.8f, 0.0f, 0.7f}
    );
    if (robot_data_->fbk.left_hand_pos_valid) {
        viz_->sphere("ROM2Full/left_hand",
            robot_data_->fbk.left_hand_pos,
            0.018, {0.0f, 0.7f, 1.0f, 0.85f}
        );
        viz_->pushTrail("ROM2Full/left_hand_traj",
            robot_data_->fbk.left_hand_pos,
            500, 5, {0.0f, 0.7f, 1.0f, 0.85f}
        );
        viz_->sphere("ROM2Full/left_hand_ref",
            robot_data_->ctrl.left_hand_pos_ref,
            0.016, {1.0f, 0.4f, 0.9f, 0.85f}
        );
        viz_->pushTrail("ROM2Full/left_hand_ref_traj",
            robot_data_->ctrl.left_hand_pos_ref,
            500, 5, {1.0f, 0.4f, 0.9f, 0.85f}
        );
        // viz_->line("ROM2Full/left_hand_error",
        //     robot_data_->fbk.left_hand_pos,
        //     robot_data_->ctrl.left_hand_pos_ref,
        //     0.003, {1.0f, 0.4f, 0.9f, 0.75f}
        // );
    }
    if (robot_data_->fbk.right_hand_pos_valid) {
        viz_->sphere("ROM2Full/right_hand",
            robot_data_->fbk.right_hand_pos,
            0.018, {0.0f, 0.4f, 1.0f, 0.85f}
        );
        viz_->pushTrail("ROM2Full/right_hand_traj",
            robot_data_->fbk.right_hand_pos,
            500, 5, {0.0f, 0.4f, 1.0f, 0.85f}
        );
        viz_->sphere("ROM2Full/right_hand_ref",
            robot_data_->ctrl.right_hand_pos_ref,
            0.016, {1.0f, 0.9f, 0.0f, 0.85f}
        );
        viz_->pushTrail("ROM2Full/right_hand_ref_traj",
            robot_data_->ctrl.right_hand_pos_ref,
            500, 5, {1.0f, 0.9f, 0.0f, 0.85f}
        );
        // viz_->line("ROM2Full/right_hand_error",
        //     robot_data_->fbk.right_hand_pos,
        //     robot_data_->ctrl.right_hand_pos_ref,
        //     0.003, {1.0f, 0.9f, 0.0f, 0.75f}
        // );
    }

    const Eigen::Vector3d cmd_b(
        robot_data_->ctrl.lin_vel_d.x(),
        robot_data_->ctrl.lin_vel_d.y(),
        0.0
    );

    const double yaw = std::atan2(robot_data_->fbk.R_B(1, 0), robot_data_->fbk.R_B(0, 0));
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    const Eigen::Vector3d cmd_world(
        c * cmd_b.x() - s * cmd_b.y(),
        s * cmd_b.x() + c * cmd_b.y(),
        0.0
    );

    constexpr double kArrowScale = 0.6;
    const Eigen::Vector3d arrow_start = robot_data_->fbk.p_B + Eigen::Vector3d(0.0, 0.0, 0.35);

    if (cmd_b.head<2>().norm() < 1.0e-6) {
        viz_->remove("ROM2Full/lin_vel_cmd");
    } else {
        viz_->arrowVector(
            "ROM2Full/lin_vel_cmd",
            arrow_start,
            kArrowScale * cmd_world,
            0.012,
            {0.0f, 1.0f, 0.0f, 1.0f}
        );
    }

    const Eigen::Vector3d actual_world(
        robot_data_->fbk.pdot_B.x(),
        robot_data_->fbk.pdot_B.y(),
        0.0
    );
    if (actual_world.head<2>().norm() < 1.0e-6) {
        viz_->remove("ROM2Full/lin_vel_actual");
    } else {
        viz_->arrowVector(
            "ROM2Full/lin_vel_actual",
            arrow_start,
            kArrowScale * actual_world,
            0.010,
            {0.0f, 0.0f, 1.0f, 1.0f}
        );
    }
}

template <typename T>
void FSM_ROM2FullOrderState<T>::readConfig(std::string config_file)
{
    std::cout << "[ FSM_ROM2FullOrderState ] readConfig: " << config_file << std::endl;
    const YAML::Node config = YAML::LoadFile(config_file);

    try {
        robot_data_->policy.onnx_path = config["policy"]["path"].as<std::string>();
        robot_data_->policy.input_name = config["policy"]["input_name"].as<std::string>();
        robot_data_->policy.output_name = config["policy"]["output_name"].as<std::string>();
        robot_data_->policy.action_scale = config["policy"]["action_scale"].as<double>();
        robot_data_->policy.action_clip = config["policy"]["action_clip"].as<double>();
        robot_data_->policy.obs_base_ang_vel_scale = config["policy"]["obs_base_ang_vel_scale"].as<double>();
        robot_data_->policy.obs_joint_vel_scale = config["policy"]["obs_joint_vel_scale"].as<double>();
        robot_data_->policy.policy_decimation = config["policy"]["policy_decimation"].as<int>();
        robot_data_->policy.history_length = config["policy"]["history_length"].as<int>();
        robot_data_->policy.policy_to_robot.clear();
        if (config["policy"]["policy_to_robot"]) {
            for (const auto& idx : config["policy"]["policy_to_robot"]) {
                robot_data_->policy.policy_to_robot.push_back(idx.as<int>());
            }
        }
        if (config["policy"]["debug_print_every"]) {
            debug_print_every_ = config["policy"]["debug_print_every"].as<int>();
        }

        YAML::Node kp_node = config["Kp"];
        YAML::Node kd_node = config["Kd"];
        YAML::Node tau_node = config["tau_limit"];
        if (config["Robot"]) {
            if (config["Robot"]["Kp"]) kp_node = config["Robot"]["Kp"];
            if (config["Robot"]["Kd"]) kd_node = config["Robot"]["Kd"];
            if (config["Robot"]["tau_limit"]) tau_node = config["Robot"]["tau_limit"];
        }

        robot_data_->param.Kp.setZero();
        robot_data_->param.Kd.setZero();
        robot_data_->param.tau_limit.setConstant(1.0e9);
        default_jpos_.setZero();
        for (int i = 0; i < static_cast<int>(num_act_joint); i++) {
            if (kp_node && i < static_cast<int>(kp_node.size())) {
                robot_data_->param.Kp[i] = kp_node[i].as<T>();
            }
            if (kd_node && i < static_cast<int>(kd_node.size())) {
                robot_data_->param.Kd[i] = kd_node[i].as<T>();
            }
            if (tau_node && i < static_cast<int>(tau_node.size())) {
                robot_data_->param.tau_limit[i] = tau_node[i].as<T>();
            }
            if (config["default_jpos"] && i < static_cast<int>(config["default_jpos"].size())) {
                default_jpos_[i] = config["default_jpos"][i].as<T>();
            }
        }

        if (config["upper_body_ik"]) {
            const YAML::Node ik = config["upper_body_ik"];
            if (ik["enabled"]) upper_body_ik_enabled_ = ik["enabled"].as<bool>();
            if (ik["com_gain"]) upper_body_com_gain_ = ik["com_gain"].as<double>();
            if (ik["orientation_gain"]) upper_body_orientation_gain_ = ik["orientation_gain"].as<double>();
            if (ik["posture_gain"]) upper_body_posture_gain_ = ik["posture_gain"].as<double>();
            if (ik["com_ref_lpf_alpha"]) {
                upper_body_com_ref_lpf_alpha_ =
                    std::clamp(ik["com_ref_lpf_alpha"].as<double>(), 0.0, 1.0);
            }
            if (ik["left_hand_task_enabled"]) {
                left_hand_task_enabled_ = ik["left_hand_task_enabled"].as<bool>();
            }
            if (ik["left_hand_task_gain"]) {
                left_hand_task_gain_ = ik["left_hand_task_gain"].as<double>();
            }
            if (ik["left_hand_circle_radius"]) {
                left_hand_circle_radius_ = ik["left_hand_circle_radius"].as<double>();
            }
            if (ik["left_hand_circle_frequency"]) {
                left_hand_circle_frequency_ = ik["left_hand_circle_frequency"].as<double>();
            }
            if (ik["left_hand_circle_dt"]) {
                left_hand_circle_dt_ = std::max(0.0, ik["left_hand_circle_dt"].as<double>());
            }
            if (ik["right_hand_task_enabled"]) {
                right_hand_task_enabled_ = ik["right_hand_task_enabled"].as<bool>();
            }
            if (ik["right_hand_task_gain"]) {
                right_hand_task_gain_ = ik["right_hand_task_gain"].as<double>();
            }
            if (ik["right_hand_circle_radius"]) {
                right_hand_circle_radius_ = ik["right_hand_circle_radius"].as<double>();
            }
            if (ik["right_hand_circle_frequency"]) {
                right_hand_circle_frequency_ = ik["right_hand_circle_frequency"].as<double>();
            }
            if (ik["right_hand_circle_dt"]) {
                right_hand_circle_dt_ = std::max(0.0, ik["right_hand_circle_dt"].as<double>());
            }
            if (ik["damping"]) upper_body_ik_damping_ = ik["damping"].as<double>();
            if (ik["max_delta_norm"]) upper_body_max_delta_norm_ = ik["max_delta_norm"].as<double>();
        }
        if (config["upper_body_wbc"]) {
            const YAML::Node wbc = config["upper_body_wbc"];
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
        if (config["virtual_torso"]) {
            const YAML::Node torso = config["virtual_torso"];
            if (torso["orientation_scale"]) {
                virtual_torso_orientation_scale_ = torso["orientation_scale"].as<double>();
            }
            if (torso["reference_base_yaw_only"]) {
                reference_base_yaw_only_ = torso["reference_base_yaw_only"].as<bool>();
            }
        }

        if (config["command"]) {
            robot_data_->ctrl.lin_vel_d.x() = config["command"]["vx"].as<double>();
            robot_data_->ctrl.lin_vel_d.y() = config["command"]["vy"].as<double>();
            robot_data_->ctrl.ang_vel_d.z() = config["command"]["wz"].as<double>();
        }
        if (const YAML::Node js = config["joint_space"]) {
            js_enable_ = js["enable"] ? js["enable"].as<bool>() : js_enable_;
            const std::string task = js["task"] ? js["task"].as<std::string>() : "a";
            js_task_b_ = (task == "b" || task == "B");
            const std::string mode = js["mode"] ? js["mode"].as<std::string>() : "swing";
            js_sequence_mode_ = (mode == "sequence" || mode == "SEQUENCE" || mode == "Sequence");
            js_locomotion_ = js["locomotion"] ? js["locomotion"].as<bool>() : js_locomotion_;
            const std::string gain = js["gain"] ? js["gain"].as<std::string>() : "low";
            js_high_gain_ = (gain == "high" || gain == "HIGH" || gain == "High");
            js_move_time_ = js["move_time"] ? js["move_time"].as<double>() : js_move_time_;
            js_forward_vx_ = js["forward_vx"] ? js["forward_vx"].as<double>() : js_forward_vx_;
            js_locomotion_duration_ = js["locomotion_duration"] ? js["locomotion_duration"].as<double>() : js_locomotion_duration_;
            js_amp_ = js["amplitude"] ? js["amplitude"].as<double>() : js_amp_;
            js_kp_high_ = js["kp_high"] ? js["kp_high"].as<double>() : js_kp_high_;
            js_kd_high_ = js["kd_high"] ? js["kd_high"].as<double>() : js_kd_high_;
            js_kp_low_ = js["kp_low"] ? js["kp_low"].as<double>() : js_kp_low_;
            js_kd_low_ = js["kd_low"] ? js["kd_low"].as<double>() : js_kd_low_;
            if (js["sequence"]) {
                js_waypoints_.clear();
                for (const auto& wp : js["sequence"]) {
                    Eigen::Matrix<T, g1::num_act_joint, 1> q = default_jpos_;
                    if (wp.size() < 17) continue;
                    for (int i = 0; i < 3; ++i) q(kTorsoJoints[static_cast<size_t>(i)]) = wp[i].as<T>();
                    for (int i = 0; i < static_cast<int>(kArmJoints.size()); ++i) {
                        q(kArmJoints[static_cast<size_t>(i)]) = wp[i + 3].as<T>();
                    }
                    js_waypoints_.push_back(q);
                }
            }
            js_sequence_mode_ = js_sequence_mode_ && !js_waypoints_.empty();
        }
    } catch (const YAML::Exception& e) {
        std::cerr << "Error loading from config file: " << e.what() << std::endl;
    }
}

template <typename T>
void FSM_ROM2FullOrderState<T>::maybePrintDebug() const
{
    if (debug_print_every_ <= 0 || (loop_count_ % debug_print_every_) != 0) {
        return;
    }

    std::cout << "[ FSM_ROM2FullOrderState ] loop=" << loop_count_
              << " torso_rpy_ref=" << last_virtual_torso_rpy_.transpose()
              << " com_meas=" << robot_data_->fbk.upper_body_com.transpose()
              << " com_ref=" << robot_data_->ctrl.upper_body_com_ref.transpose()
              << " com_ref_filt=" << robot_data_->ctrl.upper_body_com_ref_filtered.transpose()
              << " lpf_alpha=" << robot_data_->ctrl.upper_body_com_ref_lpf_alpha
              << " |e_com|=" << last_pos_err_.norm()
              << " rpy_meas=" << bodyRpyFromQuat(robot_data_->fbk.upper_body_quat).transpose()
              << " rpy_ref=" << bodyRpyFromQuat(robot_data_->ctrl.upper_body_quat_ref).transpose()
              << " |e_ori|=" << last_ori_err_.norm()
              << " |e_left_hand|=" << last_left_hand_err_.norm()
              << " |e_right_hand|=" << last_right_hand_err_.norm()
              << " |dq|=" << last_dq_total_.norm()
              << std::endl;
}

template <typename T>
std::string FSM_ROM2FullOrderState<T>::resolvePolicyPath(const std::string& raw_path, const std::string& config_file) const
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

template class FSM_ROM2FullOrderState<double>;
