#pragma once

#include <Eigen/Dense>
#include <vector>
#include <string>

#include "RobotDefinition.hpp"

// --- Feedback (sensors / sim truth): log under e.g. "/fbk/..." for HDF5 ---
struct RobotFeedback {
    Eigen::VectorXd     qpos; // generalized coordinates
    Eigen::VectorXd     qvel; // generalized velocities
    
    // Position of base
    Eigen::Vector3d     p_B = Eigen::Vector3d::Zero();
    Eigen::Vector3d     pdot_B = Eigen::Vector3d::Zero(); // linear velocity w.r.t world frame

    // Orientation of base
    Eigen::Quaterniond  quat_B = Eigen::Quaterniond::Identity();
    Eigen::Matrix3d     R_B = Eigen::Matrix3d::Identity();
    Eigen::Vector3d     varphi_B = Eigen::Vector3d::Zero();
    Eigen::Vector3d     omega_B = Eigen::Vector3d::Zero();

    // Position of CoM
    Eigen::Vector3d     p_CoM = Eigen::Vector3d::Zero();
    Eigen::Vector3d     pdot_CoM = Eigen::Vector3d::Zero();

    // Joint States
    Eigen::VectorXd     jpos;
    Eigen::VectorXd     jvel;
    Eigen::VectorXd     gravity_torq;

    // Full-body upper-body quantities used by ROM-to-full IK.
    Eigen::Vector3d     upper_body_com = Eigen::Vector3d::Zero();
    Eigen::Vector3d     upper_body_com_vel = Eigen::Vector3d::Zero();
    Eigen::MatrixXd     upper_body_com_jac;
    Eigen::Quaterniond  upper_body_quat = Eigen::Quaterniond::Identity();
    Eigen::MatrixXd     upper_body_ori_jac;
	Eigen::Vector3d     left_hand_pos = Eigen::Vector3d::Zero();
	Eigen::Vector3d     left_hand_vel = Eigen::Vector3d::Zero();
	Eigen::MatrixXd     left_hand_pos_jac;
	Eigen::Vector3d     right_hand_pos = Eigen::Vector3d::Zero();
	Eigen::Vector3d     right_hand_vel = Eigen::Vector3d::Zero();
	Eigen::MatrixXd     right_hand_pos_jac;
    Eigen::Vector3d     pingpong_ball_pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d     pingpong_ball_vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d     left_pingpong_hit_pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d     left_pingpong_hit_vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d     left_pingpong_hit_normal = Eigen::Vector3d::UnitZ();
    Eigen::Matrix3d     left_pingpong_hit_rot = Eigen::Matrix3d::Identity();
    Eigen::MatrixXd     left_pingpong_hit_pos_jac;
    Eigen::MatrixXd     left_pingpong_hit_ori_jac;
    Eigen::Vector3d     right_pingpong_hit_pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d     right_pingpong_hit_vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d     right_pingpong_hit_normal = Eigen::Vector3d::UnitZ();
    Eigen::Matrix3d     right_pingpong_hit_rot = Eigen::Matrix3d::Identity();
    Eigen::MatrixXd     right_pingpong_hit_pos_jac;
    Eigen::MatrixXd     right_pingpong_hit_ori_jac;
	bool                upper_body_com_valid = false;
	bool                upper_body_ori_valid = false;
	bool                left_hand_pos_valid = false;
	bool                right_hand_pos_valid = false;
    bool                pingpong_ball_valid = false;
    bool                left_pingpong_hit_valid = false;
    bool                right_pingpong_hit_valid = false;

    explicit RobotFeedback(int nv = g1::nDoF)
        : qpos(Eigen::VectorXd::Zero(nv + 1)),
          qvel(Eigen::VectorXd::Zero(nv)),
          jpos(Eigen::VectorXd::Zero(g1::num_act_joint)),
          jvel(Eigen::VectorXd::Zero(g1::num_act_joint)),
          gravity_torq(Eigen::VectorXd::Zero(g1::num_act_joint)),
	          upper_body_com_jac(Eigen::MatrixXd::Zero(3, g1::num_act_joint)),
	          upper_body_ori_jac(Eigen::MatrixXd::Zero(3, g1::num_act_joint)),
	          left_hand_pos_jac(Eigen::MatrixXd::Zero(3, g1::num_act_joint)),
	          right_hand_pos_jac(Eigen::MatrixXd::Zero(3, g1::num_act_joint)),
              left_pingpong_hit_pos_jac(Eigen::MatrixXd::Zero(3, g1::num_act_joint)),
              left_pingpong_hit_ori_jac(Eigen::MatrixXd::Zero(3, g1::num_act_joint)),
              right_pingpong_hit_pos_jac(Eigen::MatrixXd::Zero(3, g1::num_act_joint)),
              right_pingpong_hit_ori_jac(Eigen::MatrixXd::Zero(3, g1::num_act_joint)) {}
};

// --- Commands & actuator outputs: motion targets + torque (not "motor struct" only) ---
struct RobotCtrl {
    Eigen::Vector3d lin_vel_d = Eigen::Vector3d::Zero(); // desired linear velocity w.r.t. base frame
    Eigen::Vector3d ang_vel_d = Eigen::Vector3d::Zero(); // desired angular velocity w.r.t. base frame
    Eigen::Vector3d upper_body_com_ref = Eigen::Vector3d::Zero();
    Eigen::Vector3d upper_body_com_ref_filtered = Eigen::Vector3d::Zero();
    double upper_body_com_ref_lpf_alpha = 1.0;
    Eigen::Quaterniond upper_body_quat_ref = Eigen::Quaterniond::Identity();
    Eigen::Vector3d left_hand_pos_ref = Eigen::Vector3d::Zero();
    Eigen::Vector3d right_hand_pos_ref = Eigen::Vector3d::Zero();
    bool pingpong_hold_ball_on_racket = false;
    int pingpong_hold_racket_side = 1; // 1: right, -1: left
    double pingpong_ball_hold_clearance = 0.023;
    Eigen::Vector3d pingpong_ball_release_vel = Eigen::Vector3d::Zero();

    Eigen::VectorXd jpos_d;
    Eigen::VectorXd jvel_d;
    Eigen::VectorXd torq_d;

    explicit RobotCtrl(int = g1::nDoF)
        : jpos_d(Eigen::VectorXd::Zero(g1::num_act_joint)),
          jvel_d(Eigen::VectorXd::Zero(g1::num_act_joint)),
          torq_d(Eigen::VectorXd::Zero(g1::num_act_joint)) {}
};

// --- Parameters from config (PD, nominal posture); joint order = RobotDefinition::kJointNames / joint_names ---
struct RobotParam {
    Eigen::VectorXd Kp;
    Eigen::VectorXd Kd;
    Eigen::VectorXd tau_limit;

    explicit RobotParam(int = g1::nDoF)
        : Kp(Eigen::VectorXd::Zero(g1::num_act_joint)),
          Kd(Eigen::VectorXd::Zero(g1::num_act_joint)),
          tau_limit(Eigen::VectorXd::Constant(g1::num_act_joint, 1.0e9)) {}
};

struct PolicyConfig {
    std::string onnx_path;
    std::string input_name = "obs";
    std::string output_name = "actions";
    double action_scale = 0.25;
    double action_clip = 1.0;
    double obs_base_ang_vel_scale = 0.2;
    double obs_joint_vel_scale = 0.05;
    int policy_decimation = 1;
    int history_length = 1;
    std::vector<int> policy_to_robot;
};

struct RobotData {
    RobotFeedback fbk;
    RobotCtrl ctrl;
    RobotParam param;
    PolicyConfig policy;
    
    // n_q : number of generalized coordinates)
    // n_v : number of generalized velocities
    // n_j : number of joints
    explicit RobotData(int nv = g1::nDoF) : fbk(nv), ctrl(nv), param(nv) {}
};
