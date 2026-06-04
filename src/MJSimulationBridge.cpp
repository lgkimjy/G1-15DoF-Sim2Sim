#include "MJSimulationBridge.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace
{
constexpr int kFloatingBaseDof = 6;

Eigen::Vector3d readMjVec3(const mjtNum* data)
{
    return Eigen::Vector3d(data[0], data[1], data[2]);
}

Eigen::Matrix3d readMjMat3(const mjtNum* data)
{
    Eigen::Matrix3d mat;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            mat(row, col) = data[3 * row + col];
        }
    }
    return mat;
}

void fillRobotSiteJacobian(const mjModel* model,
                           mjData* data,
                           int site_id,
                           Eigen::MatrixXd& pos_jac,
                           Eigen::MatrixXd& ori_jac,
                           Eigen::Vector3d& vel)
{
    pos_jac.setZero();
    ori_jac.setZero();
    vel.setZero();
    if (!model || !data || site_id < 0) return;

    std::vector<mjtNum> jacp(3 * model->nv, 0.0);
    std::vector<mjtNum> jacr(3 * model->nv, 0.0);
    mj_jacSite(model, data, jacp.data(), jacr.data(), site_id);

    for (int row = 0; row < 3; ++row) {
        double v = 0.0;
        for (int col = 0; col < model->nv; ++col) {
            v += jacp[model->nv * row + col] * data->qvel[col];
        }
        vel(row) = v;
    }

    for (int joint = 0; joint < num_act_joint; ++joint) {
        const int qvel_col = kFloatingBaseDof + joint;
        if (qvel_col >= model->nv) break;
        for (int row = 0; row < 3; ++row) {
            pos_jac(row, joint) = jacp[model->nv * row + qvel_col];
            ori_jac(row, joint) = jacr[model->nv * row + qvel_col];
        }
    }
}
} // namespace

SimulationBridge::SimulationBridge(const std::string& scene_file)
    : SimulationInterface(scene_file),
      robot_(nDoF),
      state_machine_(robot_)
{
    const auto now = std::chrono::system_clock::now();
    const auto time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S");

    log_dir = CMAKE_SOURCE_DIR "/logs/" + ss.str() + "/";
    std::filesystem::create_directories(log_dir);
    logger = std::make_unique<HDF5Logger>(log_dir + log_file_name);

    std::cout << "[SimulationBridge] Constructed" << std::endl;
}

void SimulationBridge::Initialize()
{
    state_machine_.setVisualizer(&mjSim_->traj_viz_util_);
    InitializePingpongObjects();
    state_machine_.initialize();
    std::cout << "[SimulationBridge] Initialized" << std::endl;
}

void SimulationBridge::UpdateSystemObserver()
{
    if (!mjData_) return;
    
	/////	Position vector of floating-base body w.r.t {I}
    robot_.fbk.p_B(0) = mjData_->qpos[0];
    robot_.fbk.p_B(1) = mjData_->qpos[1];
    robot_.fbk.p_B(2) = mjData_->qpos[2];

    /////   Orientation of floating-base body expressed in {I} (quaternion)
    robot_.fbk.quat_B.w() = mjData_->qpos[3];
    robot_.fbk.quat_B.x() = mjData_->qpos[4];
    robot_.fbk.quat_B.y() = mjData_->qpos[5];
    robot_.fbk.quat_B.z() = mjData_->qpos[6];
    robot_.fbk.R_B = robot_.fbk.quat_B.normalized().toRotationMatrix();

    //////	Linear velocity of floating-base body expressed in {I}
    robot_.fbk.pdot_B(0) = mjData_->qvel[0];
    robot_.fbk.pdot_B(1) = mjData_->qvel[1];
    robot_.fbk.pdot_B(2) = mjData_->qvel[2];

    //////	Angular velocity of floating-base body expressed in {B}
    robot_.fbk.varphi_B(0) = mjData_->qvel[3];
    robot_.fbk.varphi_B(1) = mjData_->qvel[4];
    robot_.fbk.varphi_B(2) = mjData_->qvel[5];
    //////	Angular velocity of floating-base body expressed in {I}
    robot_.fbk.omega_B = robot_.fbk.R_B * robot_.fbk.varphi_B;

    //////  Joint positions and velocities
    for (int i = 0; i < num_act_joint; ++i) {
        robot_.fbk.jpos(i) = mjData_->qpos[i + 7];
        robot_.fbk.jvel(i) = mjData_->qvel[i + 6];
    }

    //////  Generalized coordinates
    robot_.fbk.qpos.segment<3>(0) = robot_.fbk.p_B;
    robot_.fbk.qpos(3) = robot_.fbk.quat_B.w();
    robot_.fbk.qpos(4) = robot_.fbk.quat_B.x();
    robot_.fbk.qpos(5) = robot_.fbk.quat_B.y();
    robot_.fbk.qpos(6) = robot_.fbk.quat_B.z();
    robot_.fbk.qpos.tail(num_act_joint) = robot_.fbk.jpos;

    //////  Generalized velocities
    robot_.fbk.qvel.segment<3>(0) = robot_.fbk.pdot_B;
    // robot_.fbk.qvel.segment<3>(3) = robot_.fbk.omega_B; // or varphi_B
    robot_.fbk.qvel.segment<3>(3) = robot_.fbk.varphi_B; // or varphi_B
    robot_.fbk.qvel.tail(num_act_joint) = robot_.fbk.jvel;

    robot_.fbk.upper_body_com_valid = false;
    robot_.fbk.upper_body_ori_valid = false;
    robot_.fbk.upper_body_com_jac.setZero();
    robot_.fbk.upper_body_ori_jac.setZero();
    robot_.fbk.upper_body_com_vel.setZero();
    robot_.fbk.left_hand_pos.setZero();
    robot_.fbk.left_hand_vel.setZero();
    robot_.fbk.left_hand_pos_jac.setZero();
    robot_.fbk.left_hand_pos_valid = false;
    robot_.fbk.right_hand_pos.setZero();
    robot_.fbk.right_hand_vel.setZero();
    robot_.fbk.right_hand_pos_jac.setZero();
    robot_.fbk.right_hand_pos_valid = false;
    robot_.fbk.gravity_torq.setZero();

    UpdatePingpongFeedback();
}

void SimulationBridge::UpdateUserInput()
{
    robot_.ctrl.lin_vel_d.x() = mjSim_->lin_vel_d.x();
    robot_.ctrl.lin_vel_d.y() = mjSim_->lin_vel_d.y();
    robot_.ctrl.lin_vel_d.z() = 0.0;
    robot_.ctrl.ang_vel_d.x() = 0.0;
    robot_.ctrl.ang_vel_d.y() = 0.0;
    robot_.ctrl.ang_vel_d.z() = mjSim_->ang_vel_d.z();
}

void SimulationBridge::UpdateControlCommand()
{
    state_machine_.runState();
    ApplyPingpongBallHold();

    for (int i = 0; i < std::min<int>(num_act_joint, mjModel_->nu); ++i) {
        const double tau_limit = std::max(0.0, robot_.param.tau_limit(i));
        mjData_->ctrl[i] = std::clamp(robot_.ctrl.torq_d(i), -tau_limit, tau_limit);
    }
}

void SimulationBridge::UpdateSystemVisualInfo()
{
    LogStates();
}

void SimulationBridge::LogStates()
{
    if (logger && mjData_) {
        logger->log(mjData_->time, robot_);
    }
}

void SimulationBridge::InitializePingpongObjects()
{
    if (!mjModel_) return;

    pingpong_ball_body_id_ = mj_name2id(mjModel_, mjOBJ_BODY, "pingpong_ball");
    pingpong_ball_joint_id_ = mj_name2id(mjModel_, mjOBJ_JOINT, "pingpong_ball_freejoint");
    left_pingpong_hit_site_id_ = mj_name2id(mjModel_, mjOBJ_SITE, "left_pingpong_hit_site");
    right_pingpong_hit_site_id_ = mj_name2id(mjModel_, mjOBJ_SITE, "right_pingpong_hit_site");

    pingpong_ball_qpos_addr_ = -1;
    pingpong_ball_qvel_addr_ = -1;
    if (pingpong_ball_joint_id_ >= 0) {
        pingpong_ball_qpos_addr_ = mjModel_->jnt_qposadr[pingpong_ball_joint_id_];
        pingpong_ball_qvel_addr_ = mjModel_->jnt_dofadr[pingpong_ball_joint_id_];
    }

    if (pingpong_ball_body_id_ < 0 || pingpong_ball_qpos_addr_ < 0 || pingpong_ball_qvel_addr_ < 0) {
        std::cerr << "[SimulationBridge] pingpong ball body/freejoint not found." << std::endl;
    }
    if (right_pingpong_hit_site_id_ < 0) {
        std::cerr << "[SimulationBridge] right_pingpong_hit_site not found." << std::endl;
    }
}

void SimulationBridge::UpdatePingpongFeedback()
{
    robot_.fbk.pingpong_ball_valid = false;
    robot_.fbk.left_pingpong_hit_valid = false;
    robot_.fbk.right_pingpong_hit_valid = false;
    robot_.fbk.left_pingpong_hit_vel.setZero();
    robot_.fbk.right_pingpong_hit_vel.setZero();
    robot_.fbk.left_pingpong_hit_pos_jac.setZero();
    robot_.fbk.left_pingpong_hit_ori_jac.setZero();
    robot_.fbk.right_pingpong_hit_pos_jac.setZero();
    robot_.fbk.right_pingpong_hit_ori_jac.setZero();

    if (!mjModel_ || !mjData_) return;

    if (pingpong_ball_body_id_ >= 0) {
        robot_.fbk.pingpong_ball_pos = readMjVec3(mjData_->xpos + 3 * pingpong_ball_body_id_);
        robot_.fbk.pingpong_ball_vel.setZero();
        if (pingpong_ball_qvel_addr_ >= 0 && pingpong_ball_qvel_addr_ + 2 < mjModel_->nv) {
            robot_.fbk.pingpong_ball_vel = readMjVec3(mjData_->qvel + pingpong_ball_qvel_addr_);
        }
        robot_.fbk.pingpong_ball_valid = true;
    }

    if (left_pingpong_hit_site_id_ >= 0) {
        robot_.fbk.left_pingpong_hit_pos = readMjVec3(mjData_->site_xpos + 3 * left_pingpong_hit_site_id_);
        robot_.fbk.left_pingpong_hit_rot = readMjMat3(mjData_->site_xmat + 9 * left_pingpong_hit_site_id_);
        robot_.fbk.left_pingpong_hit_normal = robot_.fbk.left_pingpong_hit_rot.col(2).normalized();
        fillRobotSiteJacobian(mjModel_,
                              mjData_,
                              left_pingpong_hit_site_id_,
                              robot_.fbk.left_pingpong_hit_pos_jac,
                              robot_.fbk.left_pingpong_hit_ori_jac,
                              robot_.fbk.left_pingpong_hit_vel);
        robot_.fbk.left_pingpong_hit_valid = true;
    }

    if (right_pingpong_hit_site_id_ >= 0) {
        robot_.fbk.right_pingpong_hit_pos = readMjVec3(mjData_->site_xpos + 3 * right_pingpong_hit_site_id_);
        robot_.fbk.right_pingpong_hit_rot = readMjMat3(mjData_->site_xmat + 9 * right_pingpong_hit_site_id_);
        robot_.fbk.right_pingpong_hit_normal = robot_.fbk.right_pingpong_hit_rot.col(2).normalized();
        fillRobotSiteJacobian(mjModel_,
                              mjData_,
                              right_pingpong_hit_site_id_,
                              robot_.fbk.right_pingpong_hit_pos_jac,
                              robot_.fbk.right_pingpong_hit_ori_jac,
                              robot_.fbk.right_pingpong_hit_vel);
        robot_.fbk.right_pingpong_hit_valid = true;
    }
}

void SimulationBridge::ApplyPingpongBallHold()
{
    if (pingpong_ball_qpos_addr_ < 0 || pingpong_ball_qvel_addr_ < 0) return;
    if (!mjModel_ || !mjData_) return;

    if (!robot_.ctrl.pingpong_hold_ball_on_racket) {
        if (pingpong_ball_hold_was_active_) {
            mjData_->qvel[pingpong_ball_qvel_addr_ + 0] = robot_.ctrl.pingpong_ball_release_vel.x();
            mjData_->qvel[pingpong_ball_qvel_addr_ + 1] = robot_.ctrl.pingpong_ball_release_vel.y();
            mjData_->qvel[pingpong_ball_qvel_addr_ + 2] = robot_.ctrl.pingpong_ball_release_vel.z();
            mjData_->qvel[pingpong_ball_qvel_addr_ + 3] = 0.0;
            mjData_->qvel[pingpong_ball_qvel_addr_ + 4] = 0.0;
            mjData_->qvel[pingpong_ball_qvel_addr_ + 5] = 0.0;
            robot_.fbk.pingpong_ball_vel = robot_.ctrl.pingpong_ball_release_vel;
        }
        pingpong_ball_hold_was_active_ = false;
        return;
    }
    pingpong_ball_hold_was_active_ = true;

    const bool use_right = robot_.ctrl.pingpong_hold_racket_side >= 0;
    const int site_id = use_right ? right_pingpong_hit_site_id_ : left_pingpong_hit_site_id_;
    if (site_id < 0) return;

    const Eigen::Vector3d site_pos = readMjVec3(mjData_->site_xpos + 3 * site_id);
    const Eigen::Matrix3d site_rot = readMjMat3(mjData_->site_xmat + 9 * site_id);
    Eigen::Vector3d normal = site_rot.col(2);
    if (normal.norm() < 1.0e-9) {
        normal = Eigen::Vector3d::UnitZ();
    } else {
        normal.normalize();
    }

    const Eigen::Vector3d ball_pos =
        site_pos + normal * std::max(0.0, robot_.ctrl.pingpong_ball_hold_clearance);

    mjData_->qpos[pingpong_ball_qpos_addr_ + 0] = ball_pos.x();
    mjData_->qpos[pingpong_ball_qpos_addr_ + 1] = ball_pos.y();
    mjData_->qpos[pingpong_ball_qpos_addr_ + 2] = ball_pos.z();
    mjData_->qpos[pingpong_ball_qpos_addr_ + 3] = 1.0;
    mjData_->qpos[pingpong_ball_qpos_addr_ + 4] = 0.0;
    mjData_->qpos[pingpong_ball_qpos_addr_ + 5] = 0.0;
    mjData_->qpos[pingpong_ball_qpos_addr_ + 6] = 0.0;

    for (int i = 0; i < 6; ++i) {
        mjData_->qvel[pingpong_ball_qvel_addr_ + i] = 0.0;
    }

    robot_.fbk.pingpong_ball_pos = ball_pos;
    robot_.fbk.pingpong_ball_vel.setZero();
    robot_.fbk.pingpong_ball_valid = true;
}
