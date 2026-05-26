/**
 * @file: robot.cpp
 * @brief: Robot KinDyn Computation Using Pinocchio
 * @author: Jun Young Kim
 */

#ifndef __ROBOT_MODEL__
#define __ROBOT_MODEL__

#include <iostream>
#include <vector>
#include <string>

#include <Eigen/Dense>
/* pinocchio related headers */
#include <pinocchio/fwd.hpp>                 // forward declarations must be included first.
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#include <pinocchio/spatial/se3.hpp>
#include "pinocchio/multibody/data.hpp"
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/center-of-mass-derivatives.hpp>
#include <pinocchio/algorithm/compute-all-terms.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/rnea.hpp>         // rnea: recursive Newton-Euler algorithm
#include <pinocchio/utils/string-generator.hpp>

#include "Utils/MathUtil.h"
#include "Utils/types.hpp"

template <typename T>
class RobotModel {
private:
public:
    // RobotModel();
    RobotModel(const std::string &urdf_path);
    ~RobotModel() {
        std::cout << "[ RobotModel ] Destructed" << std::endl;
    };

    pinocchio::FrameIndex addOffsetFrame(const std::string& new_frame_name, const std::string& parent_frame_name, const Vec3<T>& offset);
    void loadRobotModel(const std::string &urdf_path);
    void printModelInfo();
    void initializeMatrices();
    void setState(Eigen::VectorXd xi_quat, Eigen::VectorXd xidot);
    void computeForwardKinematics();
    void computeDynamics();
    void computeCoMMotion();
    void computeCentroidalDynamics();
    void computeEEKinematics(int frameIdx, Vec3<T> &pos, Vec3<T> &vel, Mat3<T> &Rot, 
                             Vec3<T> &omega, D6Mat<T> &J, D6Mat<T> &Jdot);
    void computeOffsetEEKinematics(int frameIdx, Vec3<T> offset, 
                                    Vec3<T> &pos, Vec3<T> &vel, Mat3<T> &Rot, 
                                    Vec3<T> &omega, D6Mat<T> &J, D6Mat<T> &Jdot);
    bool initializeUpperBodyKinDyn(const std::string& subtree_joint_name,
                                   const std::string& orientation_frame_name);
    bool computeUpperBodyKinDyn(const Eigen::VectorXd& xi_quat,
                                const Eigen::VectorXd& xidot);
    void computeZMP();
    void computeDCM();
    
    /// @todo:
    inline void getLinkPosition();
    inline void getLinkOrientation();
    inline const pinocchio::Model &getModel() const { return model_; }
    inline const pinocchio::Data &getData() const { return data_; }
    inline const double &getTotalMass() const { return data_.mass[0]; }

    pinocchio::Model model_;
    pinocchio::Data  data_;

    int nq_, nv_, nj_;
    double gravity_;
    double mass_;

    DMat<T> pin_T;

    //////////////////////////////////////////////////////////////////////
	/////	Additional Frame Index
	//////////////////////////////////////////////////////////////////////
    std::vector<pinocchio::FrameIndex> lhand_ee_idx_;
    std::vector<pinocchio::FrameIndex> rhand_ee_idx_;
    std::vector<pinocchio::FrameIndex> lfoot_frame_idx_;
    std::vector<pinocchio::FrameIndex> rfoot_frame_idx_;

	//////////////////////////////////////////////////////////////////////
    // Generalized Coordinates
	//////////////////////////////////////////////////////////////////////
    DVec<T>     xi_quat_;       // Generalized coordinates (pos, quat{x,y,z,w}, joint pos)
    DVec<T>     xidot_;         // Generalized velocities (vel, ang vel in {B}, joint vel)
    DVec<T>     xidot_tmp_;     // for saving previous generalized velocities
    DVec<T>     xiddot_;        // Generalized accelerations in numerical differentiation

    DVec<T>     jpos_;          // Joint position
    DVec<T>     jvel_;          // Joint velocity
    DVec<T>     jacc_;          // Joint acceleration

    Vec3<T>     p_B_;           // Position of floating-base body expressed in {I}
    Vec3<T>     pdot_B_;        // Linear velocity of floating-base body expressed in {I}

    Quat<T>     quat_B_;        // Quaternion of floating-base body expressed in {I}
    Mat3<T>     R_B_;           // Rotation matrix of floating-base body expressed in {I}
    Vec3<T>     euler_B_;       // Euler angles of floating-base body expressed in {I}
    Vec3<T>     varphi_B_;      // Angular velocity of floating-base body expressed in {B}
    Vec3<T>     omega_B_;       // Angular velocity of floating-base body expressed in {I}
    Vec3<T>     omegaDot_B_;

    D6Mat<T>    J_B_, Jdot_B_;
    D3Mat<T>    Jp_B_, Jdotp_B_;
    D3Mat<T>    Jr_B_, Jdotr_B_;

    /// Center of Mass Motion
    Vec3<T>     p_CoM_;        // Position of Center of Mass expressed in {I}
    Vec3<T>     pdot_CoM_;     // Linear velocity of Center of Mass expressed in {I}
    Vec3<T>     pddot_CoM_;    // Linear acceleration of Center of Mass expressed in {I}
    D3Mat<T>    J_CoM_;
    D3Mat<T>    Jdot_CoM_;

    bool upper_body_kin_dyn_ready_ = false;
    pinocchio::JointIndex upper_body_subtree_joint_id_ = 0;
    pinocchio::FrameIndex upper_body_orientation_frame_id_ = 0;
    Vec3<T>     upper_body_com_;
    Vec3<T>     upper_body_com_vel_;
    Quat<T>     upper_body_quat_;
    D3Mat<T>    J_upper_body_com_;
    D3Mat<T>    J_upper_body_ori_;
    bool        left_hand_kin_ready_ = false;
    Vec3<T>     left_hand_pos_;
    Vec3<T>     left_hand_vel_;
    D3Mat<T>    J_left_hand_pos_;
    bool        right_hand_kin_ready_ = false;
    Vec3<T>     right_hand_pos_;
    Vec3<T>     right_hand_vel_;
    D3Mat<T>    J_right_hand_pos_;
    DVec<T>     gravity_torq_;

	//////////////////////////////////////////////////////////////////////
	/////	Dynamics Related Terms : Inertial frame-based
	//////////////////////////////////////////////////////////////////////
    Mat3<T>     trunk_inertia_; // Trunk inertia matrix
    DMat<T>     M_mat_;         //  Joint space inertia matrix
    DMat<T>     C_mat_;         //  Coriolis & Centrifugal matrix
    DVec<T>     g_vec_;         //	Gravity force vector
    DVec<T>     nle_;           //	Non-linear effects -> C_mat_ * xidot_ + g_vec_

    // Centroidal Dynamics
    Vec3<T>     l_B_, k_B_;     //	Linear & angular momentum @{B}
    Vec3<T>     l_CoM_, k_CoM_; //	Linear & angular momentum @{CoM}
    Vec3<T>     ldot_CoM_, kdot_CoM_; //	Time derivative of linear & angular momentum @{CoM}
    Vec6<T>     h_B_;           //	Momentum w.r.t. {B} expressed in {I}
    Vec6<T>     h_CoM_;         //	Time derivative of h_CoM
    Vec6<T>     hdot_CoM_;

    D6Mat<T>    A_CoM_;         //	Centroidal momentum matrix (CMM)
    D6Mat<T>    Adot_CoM_;      //	Time derivative of CMM
    D3Mat<T>    Ap_CoM_;        //	Centroidal momentum matrix (CMM) - Linear
    D3Mat<T>    Ar_CoM_;        //	Centroidal momentum matrix (CMM) - Angular
    D3Mat<T>    Adotp_CoM_;     //	Time derivative of Ap_CoM
    D3Mat<T>    Adotr_CoM_;     //	Time derivative of Ar_CoM

    Vec3<T>     zmp_;           //	ZMP
    Vec3<T>     dcm_;           //	DCM (CP)
    Vec3<T>     dcm_local_;     //	DCM (CP)
};

#endif // __ROBOT_MODEL__
