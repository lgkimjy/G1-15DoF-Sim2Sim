#ifndef __FSM_PINGPONG_TASK_STATE_HPP__
#define __FSM_PINGPONG_TASK_STATE_HPP__

#include <Eigen/Dense>
#include <yaml-cpp/yaml.h>
#include <mujoco/mujoco.h>

#include <array>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "Controller/OnnxParser/OnnxPolicy.hpp"
#include "Interface/MuJoCo/traj_viz_util.hpp"
#include "KinDyn/RobotModel.hpp"
#include "RobotDefinition.hpp"
#include "RobotStates.hpp"
#include "StateMachine/States.hpp"
#include "Utils/BallTrajectoryEstimator.hpp"

class DecomposedWBC;

using namespace g1;

template <typename T>
class FSM_PingpongTaskState : public States {
public:
    explicit FSM_PingpongTaskState(RobotData& robot);
    ~FSM_PingpongTaskState() override;

    void onEnter() override;
    void runNominal() override;
    void checkTransition() override {};
    void runTransition() override {};
    void setVisualizer(mujoco::TrajVizUtil* visualizer) override;

private:
    RobotData* robot_data_;
    mujoco::TrajVizUtil* viz_ = nullptr;

    void readConfig(const std::string& config_file);
    void updateJPosPlanner();
    void updateCommand();
    void updateBallState();
    void updateVisualization();
    void updateModel();

    Eigen::VectorXd makeObservation() const;
    void updateObservation();
    void updateAction();
    void applyPolicyAction(const Eigen::VectorXd& action);
    bool initializeKinDynModel();
    bool initializeReferenceModel();
    bool updateReferenceFromAction(const Eigen::VectorXd& action);
    void updateUpperBodyReferences();
    void updateOneHandPingpongReference(const Eigen::Vector3d& home_pos,
                                        Eigen::Vector3d& pos_ref,
                                        Eigen::Vector3d& normal_ref);
    void applyUpperBodyWbcTorque();
    void updateAppliedActionObservation(const Eigen::VectorXd& action);
    std::string resolvePolicyPath(const std::string& raw_path, const std::string& config_file) const;

    double t_mov_ = 1.0;
    Eigen::Matrix<T, num_act_joint, 1> default_jpos_;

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
    Eigen::Vector3d last_virtual_torso_rpy_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d upper_body_com_ref_filtered_ = Eigen::Vector3d::Zero();
    bool upper_body_com_ref_filter_initialized_ = false;

    std::unique_ptr<RobotModel<T>> robot_model_;
    std::unique_ptr<DecomposedWBC> upper_body_wbc_;
    bool kin_dyn_ready_ = false;
    mjModel* ref_model_ = nullptr;
    mjData* ref_data_ = nullptr;
    int ref_torso_body_id_ = -1;
    std::array<int, g1_reduced_order::num_act_joint> ref_action_qpos_addr_{};

    bool left_hand_task_enabled_ = false;
    bool right_hand_task_enabled_ = true;
    Eigen::Vector3d left_hand_anchor_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d right_hand_anchor_ = Eigen::Vector3d::Zero();
    bool left_hand_anchor_initialized_ = false;
    bool right_hand_anchor_initialized_ = false;
    bool racket_balance_enabled_ = true;
    Eigen::Vector3d right_racket_anchor_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d right_racket_home_com_offset_yaw_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d right_racket_tip_axis_home_yaw_ = Eigen::Vector3d::UnitX();
    Eigen::Vector3d right_racket_pos_ref_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d right_racket_normal_ref_ = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d right_racket_tip_axis_ref_ = Eigen::Vector3d::UnitX();
    bool right_racket_anchor_initialized_ = false;
    bool right_racket_balance_active_ = false;
    bool right_racket_task_active_ = false;
    bool racket_balance_follow_upper_body_com_ = true;
    double racket_balance_ball_pos_gain_ = 0.6;
    double racket_balance_ball_vel_gain_ = 0.08;
    double racket_balance_tilt_pos_gain_ = 12.0;
    double racket_balance_tilt_vel_gain_ = 2.0;
    double racket_balance_pos_kp_ = 1800.0;
    double racket_balance_pos_kd_ = 40.0;
    double racket_balance_normal_kp_ = 90.0;
    double racket_balance_normal_kd_ = 14.0;
    double racket_balance_max_xy_offset_ = 0.045;
    double racket_balance_max_tilt_ = 0.28;
    double racket_balance_tip_axis_weight_ = 0.35;
    double racket_balance_racket_task_scale_ = 2.5;
    double racket_balance_com_task_scale_ = 0.15;
    double racket_balance_torso_ori_task_scale_ = 0.25;
    double racket_balance_capture_radius_ = 0.12;
    double racket_balance_capture_height_min_ = -0.02;
    double racket_balance_capture_height_max_ = 0.14;
    double racket_balance_racket_normal_task_scale_ = -1.0;

    bool one_hand_pingpong_enabled_ = false;
    double one_hand_pingpong_start_delay_ = 0.02;
    double one_hand_pingpong_target_apex_height_ = 0.12;
    double one_hand_pingpong_contact_clearance_ = 0.023;
    double one_hand_pingpong_min_prediction_time_ = 0.04;
    double one_hand_pingpong_max_prediction_time_ = 0.75;
    double one_hand_pingpong_max_xy_offset_ = 0.06;
    double one_hand_pingpong_stroke_height_ = 0.040;
    double one_hand_pingpong_apex_error_stroke_gain_ = 0.04;
    double one_hand_pingpong_max_stroke_height_ = 0.060;
    double one_hand_pingpong_stroke_duration_ = 0.22;
    double one_hand_pingpong_stroke_lead_time_ = 0.12;
    double one_hand_pingpong_stroke_refractory_ = 0.36;
    double one_hand_pingpong_trigger_height_min_ = 0.0;
    double one_hand_pingpong_trigger_height_max_ = 0.075;
    double one_hand_pingpong_trigger_down_vel_ = -0.08;
    double one_hand_pingpong_surface_height_min_ = 0.012;
    double one_hand_pingpong_surface_height_max_ = 0.045;
    double one_hand_pingpong_surface_capture_radius_ = 0.075;
    double one_hand_pingpong_prediction_capture_radius_ = 0.10;
    double one_hand_pingpong_surface_velocity_lead_time_ = 0.10;
    double one_hand_pingpong_tilt_pos_gain_ = 0.25;
    double one_hand_pingpong_tilt_vel_gain_ = 0.02;
    double one_hand_pingpong_max_tilt_ = 0.10;
    bool one_hand_pingpong_prediction_valid_ = false;
    bool one_hand_pingpong_stroke_active_ = false;
    double one_hand_pingpong_stroke_start_time_ = -1.0;
    double one_hand_pingpong_last_stroke_time_ = -1.0;
    Eigen::Vector3d one_hand_pingpong_contact_ref_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d one_hand_pingpong_apex_ref_ = Eigen::Vector3d::Zero();

    bool upper_body_wbc_enabled_ = true;
    double upper_body_wbc_task_weight_ = 1.0;
    double upper_body_wbc_qddot_ref_weight_ = 0.02;
    double upper_body_wbc_tau_weight_ = 1.0e-5;
    double upper_body_wbc_regularization_ = 1.0e-8;
    double upper_body_wbc_com_kp_ = 5000.0;
    double upper_body_wbc_com_kd_ = 35.0;
    double upper_body_wbc_ori_kp_ = 120.0;
    double upper_body_wbc_ori_kd_ = 18.0;
    double upper_body_wbc_hand_kp_ = 2800.0;
    double upper_body_wbc_hand_kd_ = 24.0;
    double upper_body_wbc_posture_kp_ = 100.0;
    double upper_body_wbc_posture_kd_ = 0.0;
    double upper_body_com_ref_lpf_alpha_ = 0.1;
    double virtual_torso_orientation_scale_ = 1.0;
    bool reference_base_yaw_only_ = true;
    int debug_print_every_ = 0;

    pingpong::BallTrajectoryEstimator ball_estimator_;
    Eigen::Vector3d current_ball_pos_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d current_ball_vel_ = Eigen::Vector3d::Zero();
    bool current_ball_valid_ = false;
    Eigen::Vector3d ball_initial_pos_{0.55, -0.28, 1.05};
    Eigen::Vector3d ball_initial_vel_{0.0, 0.0, 0.0};
    double ball_radius_ = 0.020;
    double prediction_horizon_ = 1.0;
    double prediction_dt_ = 0.03;
    bool show_ball_prediction_ = false;
    bool hold_ball_on_enter_ = true;
    double hold_ball_duration_ = -1.0;
    int hold_ball_racket_side_ = 1;
    double hold_ball_clearance_ = 0.023;
    Eigen::Vector3d hold_ball_release_vel_{0.18, -0.08, 0.0};
};

#endif // __FSM_PINGPONG_TASK_STATE_HPP__
