#ifndef __FSM_FSM_ROM2FullOrderState_HPP__
#define __FSM_FSM_ROM2FullOrderState_HPP__

#include <array>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

#include "RobotDefinition.hpp"
#include "States.hpp"
#include "RobotStates.hpp"

#include "Interface/MuJoCo/traj_viz_util.hpp"
#include "KinDyn/RobotModel.hpp"
#include "Utils/JointTrajectory.h"

#include "Controller/OnnxParser/OnnxPolicy.hpp"

class DecomposedWBC;

using namespace g1;

template <typename T>
class FSM_ROM2FullOrderState : public States {
public:
    explicit FSM_ROM2FullOrderState(RobotData& robot);
    ~FSM_ROM2FullOrderState() override;

    void onEnter() override;
    void runNominal() override;
    void checkTransition() override {};
    void runTransition() override {};
    void setVisualizer(mujoco::TrajVizUtil* visualizer) override;

private:
    RobotData* robot_data_;
    mujoco::TrajVizUtil* viz_ = nullptr;
    
    OnnxPolicy policy_;

    int loop_count_ = 0;
    int action_dim_ = 0;
    int frame_obs_dim_ = 0;
    int policy_obs_dim_ = 0;
    std::vector<int> policy_to_robot_;

    Eigen::VectorXd raw_action_;
    Eigen::VectorXd clipped_action_;
    Eigen::VectorXd last_good_raw_action_;
    Eigen::VectorXd last_action_obs_;
    Eigen::VectorXd frame_obs_;
    Eigen::VectorXd obs_;
    std::deque<Eigen::VectorXd> obs_history_;

    Eigen::Matrix<T, num_act_joint, 1>      default_jpos_;
    Eigen::Vector3d last_virtual_torso_rpy_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_pos_err_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_ori_err_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_left_hand_err_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_right_hand_err_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d upper_body_com_ref_filtered_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d left_hand_circle_anchor_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d right_hand_circle_anchor_ = Eigen::Vector3d::Zero();
    Eigen::VectorXd last_dq_primary_;
    Eigen::VectorXd last_dq_secondary_;
    Eigen::VectorXd last_dq_total_;
    Eigen::VectorXd ik_joint_target_;
    bool upper_body_com_ref_filter_initialized_ = false;
    bool left_hand_circle_initialized_ = false;
    bool right_hand_circle_initialized_ = false;

    bool upper_body_ik_enabled_ = true;
    double upper_body_com_gain_ = 500.0;
    double upper_body_orientation_gain_ = 10.0;
    double upper_body_posture_gain_ = 0.5;
    double upper_body_com_ref_lpf_alpha_ = 0.01;
    bool left_hand_task_enabled_ = false;
    double left_hand_task_gain_ = 0.5;
    double left_hand_circle_radius_ = 0.04;
    double left_hand_circle_frequency_ = 0.5;
    double left_hand_circle_dt_ = 0.001;
    bool right_hand_task_enabled_ = false;
    double right_hand_task_gain_ = 0.5;
    double right_hand_circle_radius_ = 0.04;
    double right_hand_circle_frequency_ = 0.5;
    double right_hand_circle_dt_ = 0.001;
    double upper_body_ik_damping_ = 1.0e-4;
    double upper_body_max_delta_norm_ = 10;
    bool upper_body_wbc_enabled_ = true;
    double upper_body_wbc_task_weight_ = 1.0;
    double upper_body_wbc_qddot_ref_weight_ = 0.02;
    double upper_body_wbc_tau_weight_ = 1.0e-5;
    double upper_body_wbc_regularization_ = 1.0e-8;
    double upper_body_wbc_com_kp_ = 250.0;
    double upper_body_wbc_com_kd_ = 35.0;
    double upper_body_wbc_ori_kp_ = 120.0;
    double upper_body_wbc_ori_kd_ = 18.0;
    double upper_body_wbc_hand_kp_ = 180.0;
    double upper_body_wbc_hand_kd_ = 24.0;
    double upper_body_wbc_posture_kp_ = 12.0;
    double upper_body_wbc_posture_kd_ = 2.0;
    double virtual_torso_orientation_scale_ = 1.0;
    bool reference_base_yaw_only_ = true;
    int debug_print_every_ = 0;

    bool js_enable_ = false;
    bool js_task_b_ = false;
    bool js_locomotion_ = false;
    bool js_high_gain_ = false;
    bool js_started_ = false;
    bool js_sequence_mode_ = false;
    int js_dir_ = 1;
    int js_waypoint_idx_ = 0;
    int js_waypoint_dir_ = 1;
    double js_move_time_ = 1.0;
    double js_next_replan_time_ = 0.0;
    double js_forward_vx_ = 0.3;
    double js_locomotion_duration_ = 4.0;
    double js_amp_ = 0.25;
    double js_kp_high_ = 80.0;
    double js_kd_high_ = 3.0;
    double js_kp_low_ = 25.0;
    double js_kd_low_ = 0.8;

    CP2P_Traj<g1::num_act_joint, T> Joint_Traj_;
    Eigen::Matrix<T, g1::num_act_joint, 1> jpos_init_;
    Eigen::Matrix<T, g1::num_act_joint, 1> jpos_ref_;
    Eigen::Matrix<T, g1::num_act_joint, 1> target_jpos_;
    Eigen::Matrix<T, g1::num_act_joint, 1> target_jvel_;
    Eigen::Matrix<T, g1::num_act_joint, 1> target_jacc_;
    std::vector<Eigen::Matrix<T, g1::num_act_joint, 1>> js_waypoints_;

    mjModel* ref_model_ = nullptr;
    mjData* ref_data_ = nullptr;
    int ref_torso_body_id_ = -1;
    std::array<int, g1_reduced_order::num_act_joint> ref_action_qpos_addr_{};

    std::unique_ptr<RobotModel<T>> robot_model_;
    std::unique_ptr<DecomposedWBC> upper_body_wbc_;
    bool kin_dyn_ready_ = false;

    Eigen::VectorXd makeObservation() const;
    void updateObservation();
    void updateAction();
    void applyPolicyAction(const Eigen::VectorXd& action);
    void applyUpperBodyNullspaceIk(const Eigen::VectorXd& action);
    void applyUpperBodyWbcTorque();
    void applyBodyTwistCommand(const Eigen::VectorXd& action);
    void updateJointSpaceCommand();
    void updateJointSpacePlanner();
    void updateUppJointPDCtrl();
    void updateAppliedActionObservation(const Eigen::VectorXd& action);
    std::string resolvePolicyPath(const std::string& raw_path, const std::string& config_file) const;
    bool initializeKinDynModel();
    bool initializeReferenceModel();
    bool updateReferenceFromAction(const Eigen::VectorXd& action);
    void maybePrintDebug() const;

    void updateModel();
    void updateCommand();
    void updateVisualization();
    void readConfig(std::string config_file);
};

#endif // __FSM_ROM15DOF_HPP__
