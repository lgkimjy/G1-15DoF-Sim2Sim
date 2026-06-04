#include "RobotModel.hpp"

template <typename T>
RobotModel<T>::RobotModel(const std::string &urdf_path)
{
    auto basename = [](std::string p) {
        auto pos = p.find_last_of("/\\");
        return (pos == std::string::npos) ? p : p.substr(pos + 1);
    };
    loadRobotModel(urdf_path);
    initializeMatrices();
    std::cout << "[ RobotModel ] " << basename(urdf_path) << " Constructed" << std::endl;
}

template <typename T>
void RobotModel<T>::loadRobotModel(const std::string &urdf_path) 
{
    // Ref: https://github.com/stack-of-tasks/pinocchio/issues/735
    std::string urdf_filename = std::string(urdf_path);
    pinocchio::JointModelFreeFlyer root_joint;                          // for humanoid robots, floating base coordinates
    pinocchio::urdf::buildModel(urdf_filename, root_joint, model_);     // build the model from the URDF file (floating base)

    // Arm index
    // Wrist Yaw
    //    ↑       z ↑
    //    |---      |
    //    |         +---→ x
    // pinocchio::FrameIndex lhand_ee_ = addOffsetFrame("lhand_ee", "left_wrist_yaw_link", Vec3<T>(0.0415, 0.003, 0)); //"0.0415 0.003 0" or "0.046 0 0"
    // pinocchio::FrameIndex rhand_ee_ = addOffsetFrame("rhand_ee", "right_wrist_yaw_link", Vec3<T>(0.0415, 0.003, 0)); //"0.0415 0.003 0" or "0.046 0 0"
    // pinocchio::FrameIndex lhand_ee_ = addOffsetFrame("lhand_ee", "left_wrist_yaw_link", Vec3<T>(0.1415, 0.003, 0.0)); //"0.0415 0.003 0" or "0.046 0 0"
    pinocchio::FrameIndex lhand_ee_ = addOffsetFrame("lhand_ee", "left_wrist_yaw_link", Vec3<T>(0.1215, 0.0, 0)); //"0.0415 0.003 0" or "0.046 0 0"
    // pinocchio::FrameIndex rhand_ee_ = addOffsetFrame("rhand_ee", "right_wrist_yaw_link", Vec3<T>(0.1415, 0.003, 0.0)); //"0.0415 0.003 0" or "0.046 0 0"
    pinocchio::FrameIndex rhand_ee_ = addOffsetFrame("rhand_ee", "right_wrist_yaw_link", Vec3<T>(0.1215, 0.0, 0)); //"0.0415 0.003 0" or "0.046 0 0"

    lhand_ee_idx_ = {lhand_ee_};
    rhand_ee_idx_ = {rhand_ee_};

    //  Foot index
    //  1 --- 3 --- toe
    //  |     |
    //  |  0  | -- ankle
    //  |     |
    //  2 --- 4 --- heel         
    pinocchio::FrameIndex lfoot_frame0_idx_ = addOffsetFrame("left_foot_contact0", "left_ankle_roll_link", Vec3<T>(0.0, 0.0, -0.03));
    pinocchio::FrameIndex lfoot_frame1_idx_ = addOffsetFrame("left_foot_contact1", "left_ankle_roll_link", Vec3<T>(0.12, 0.03, -0.03));
    pinocchio::FrameIndex lfoot_frame2_idx_ = addOffsetFrame("left_foot_contact2", "left_ankle_roll_link", Vec3<T>(-0.05, 0.025, -0.03));
    pinocchio::FrameIndex lfoot_frame3_idx_ = addOffsetFrame("left_foot_contact3", "left_ankle_roll_link", Vec3<T>(0.12, -0.03, -0.03));
    pinocchio::FrameIndex lfoot_frame4_idx_ = addOffsetFrame("left_foot_contact4", "left_ankle_roll_link", Vec3<T>(-0.05, -0.025, -0.03));

    pinocchio::FrameIndex rfoot_frame0_idx_ = addOffsetFrame("right_foot_contact0", "right_ankle_roll_link", Vec3<T>(0.0, 0.0, -0.03));
    pinocchio::FrameIndex rfoot_frame1_idx_ = addOffsetFrame("right_foot_contact1", "right_ankle_roll_link", Vec3<T>(0.12, -0.03, -0.03));
    pinocchio::FrameIndex rfoot_frame2_idx_ = addOffsetFrame("right_foot_contact2", "right_ankle_roll_link", Vec3<T>(-0.05, 0.025, -0.03));
    pinocchio::FrameIndex rfoot_frame3_idx_ = addOffsetFrame("right_foot_contact3", "right_ankle_roll_link", Vec3<T>(0.12, 0.03, -0.03));
    pinocchio::FrameIndex rfoot_frame4_idx_ = addOffsetFrame("right_foot_contact4", "right_ankle_roll_link", Vec3<T>(-0.05, -0.025, -0.03));

    lfoot_frame_idx_ = {lfoot_frame0_idx_, lfoot_frame1_idx_, lfoot_frame4_idx_, lfoot_frame3_idx_, lfoot_frame2_idx_};
    rfoot_frame_idx_ = {rfoot_frame0_idx_, rfoot_frame1_idx_, rfoot_frame4_idx_, rfoot_frame3_idx_, rfoot_frame2_idx_};

    model_.gravity.linear() << 0.0, 0.0, -9.81;
    data_ = pinocchio::Data(model_);

    nq_ = model_.nq;
    nv_ = model_.nv;
    nj_ = nv_ - 6;
    gravity_ = 9.81;

    // printModelInfo();
}

template <typename T>
void RobotModel<T>::printModelInfo()
{
    std::cout << "=== Model Information for " << model_.name << " ===" << std::endl;

    // 1. Generalized Coordinates (nq, nv)
    std::cout << "\n[Generalized Coordinates]" << std::endl;
    std::cout << "nq (Configuration Size): " << model_.nq << std::endl;
    std::cout << "nv (Velocity Size): " << model_.nv << std::endl;
    std::cout << "nj (Joint Size): " << nj_ << std::endl;

    // 2. Total Frames and Links Information (only BODY type)
    std::cout << "\n[Frames and Links]" << std::endl;
    std::cout << "Total Frames: " << model_.nframes << std::endl;
    for (pinocchio::FrameIndex i = 0; i < model_.nframes; ++i) {
        const pinocchio::Frame& frame = model_.frames[i];
        // frameTypeToString instead of type's integer value
        if (frame.type == pinocchio::BODY) { // only BODY type
            std::cout << "Frame ID: " << i << ", Name: " << frame.name 
                      << ", Parent: " << model_.frames[frame.parent].name 
                      << ", Type ID: " << static_cast<int>(frame.type) << std::endl;
        }
    }
    // robot mass
    std::cout << "\n[Robot Mass]" << std::endl;
    std::cout << "Robot Mass: " << computeTotalMass(model_) << std::endl;
}

template <typename T>
void RobotModel<T>::setState(Eigen::VectorXd xi_quat, Eigen::VectorXd xidot)
{
    // MuJoCo free joint:
    //   qpos = world position + quat(w, x, y, z)
    //   qvel = world linear velocity + body-local angular velocity
    // Pinocchio free-flyer:
    //   q    = world position + quat(x, y, z, w)
    //   v    = body-local linear velocity + body-local angular velocity

    // Position vector of floating base body w.r.t. {I}
    p_B_ = xi_quat.segment(0, 3);  // Eigen::Vector3d base_position = data_.oMi[1].translation();
    
    // swap needed for pinocchio , pinocchio use (x,y,z,w), mujoco use (w,x,y,z), Eigen uses (w,x,y,z) for quaternion
    xi_quat_[3] = xi_quat[4];
    xi_quat_[4] = xi_quat[5];
    xi_quat_[5] = xi_quat[6];
    xi_quat_[6] = xi_quat[3];
    
    // Orientation of floating base body expressed in {I}
    // quat_B_ = Eigen::Quaternion<T>(xi_quat[3], xi_quat[4], xi_quat[5], xi_quat[6]);
    quat_B_.w() = xi_quat[3];
    quat_B_.x() = xi_quat[4];
    quat_B_.y() = xi_quat[5];
    quat_B_.z() = xi_quat[6];
    R_B_ = quat_B_.toRotationMatrix();
    euler_B_ = Rot2EulZXY(R_B_); // yaw, roll, pitch
    
    // Linear velocity of floating base body expressed in {I}
    pdot_B_ = xidot.segment(0, 3);  

    // Angular velocity of floating base body expressed in {B}
    varphi_B_ = xidot.segment(3, 3);
    omega_B_ = R_B_ * varphi_B_;

    for (int i = 0; i < nj_; i++) {
        jpos_[i] = xi_quat[7 + i];
        jvel_[i] = xidot[6 + i];
    }

    xi_quat_.segment(0, 3) = p_B_; // {I}
    xidot_.segment(0, 3) = R_B_.transpose() * pdot_B_; // {I} -> {B}
    xidot_.segment(3, 3) = 0.5 * varphi_B_; // {B}, matched to MuJoCo quaternion integration
    for(int i = 0; i < nj_; i++) {
        xi_quat_[7+i] = jpos_[i];
        xidot_[6+i] = jvel_[i];
    }

	/////	Compute joint acceleration by numerical diff.
	xiddot_ = (xidot_ - xidot_tmp_) / 0.001;
	xidot_tmp_ = xidot_;

    pin_T.setIdentity();
    pin_T.template block<3,3>(0,0) = R_B_;          // Set rotation part for translation
    pin_T.template block<3,3>(3,3) = R_B_;          // Set rotation part for rotation
}

template <typename T>
void RobotModel<T>::computeForwardKinematics()
{
    // loadRobotModel(std::string(CMAKE_SOURCE_DIR"/model/g1_description/g1_29dof_with_hand.urdf"));
    // std::cout << "[ RobotModel ][ computeForwardKinematics ]"<< std::endl;
    // pinocchio::forwardKinematics(model_, data_, xi_quat_, xidot_, xiddot_);
    pinocchio::forwardKinematics(model_, data_, xi_quat_);
    pinocchio::updateFramePlacements(model_, data_);
    pinocchio::computeJointJacobians(model_, data_, xi_quat_);
    pinocchio::computeJointJacobiansTimeVariation(model_, data_, xi_quat_, xidot_);

    // Check the frame ID of the floating base link (URDF에서 실제 이름으로 변경 필요)
    std::string base_frame_name = "root_joint"; // Name of the floating base link
    pinocchio::FrameIndex base_frame_id = model_.getFrameId(base_frame_name);
    if (base_frame_id == 0) {
        std::cerr << "[Error] Base frame '" << base_frame_name << "' not found in model!" << std::endl;
        exit(0);
    }

    // Compute the Jacobian of the floating base link
    J_B_.resize(6, model_.nv);
    J_B_.setZero();
    pinocchio::getFrameJacobian(model_, data_, 1, pinocchio::LOCAL_WORLD_ALIGNED, J_B_);
    // J_B_ = J_B_ * pin_T.transpose();
    Jp_B_ = J_B_.block(0, 0, 3, model_.nv); // Linear velocity Jacobian
    Jr_B_ = J_B_.block(3, 0, 3, model_.nv); // Angular velocity Jacobian

    // Compute the time derivative of the Jacobian of the floating base link
    Jdot_B_.resize(6, model_.nv);
    Jdot_B_.setZero();
    pinocchio::getFrameJacobianTimeVariation(model_, data_, 1, pinocchio::LOCAL_WORLD_ALIGNED, Jdot_B_);
    // Jdot_B_ = Jdot_B_ * pin_T.transpose();
    Jdotp_B_ = Jdot_B_.block(0, 0, 3, model_.nv); // Linear velocity time derivative
    Jdotr_B_ = Jdot_B_.block(3, 0, 3, model_.nv); // Angular velocity time derivative
}

template <typename T>
void RobotModel<T>::computeDynamics()
{
    // not neccessary since computeForwardKinematics() will be called before this function all the time
    // pinocchio::updateFramePlacements(model_, data_);
    // pinocchio::computeJointJacobians(model_, data_, xi_quat_);
    // pinocchio::computeJointJacobiansTimeVariation(model_, data_, xi_quat_, xidot_);

    pinocchio::crba(model_, data_, xi_quat_);
    M_mat_ = data_.M; // make M_mat_ symmetric
    M_mat_.template triangularView<Eigen::StrictlyLower>() = M_mat_.transpose().template triangularView<Eigen::StrictlyLower>();
    mass_ = computeTotalMass(model_);
    
    pinocchio::computeCoriolisMatrix(model_, data_, xi_quat_, xidot_);
    C_mat_ = data_.C;
    pinocchio::computeGeneralizedGravity(model_, data_, xi_quat_);
    g_vec_ = data_.g;
    pinocchio::nonLinearEffects(model_, data_, xi_quat_, xidot_); // /// checked that nle equals to C_mat_ * xidot_ + g_vec_ 
    nle_ = data_.nle;

    pinocchio::ccrba(model_, data_, xi_quat_, Eigen::VectorXd::Zero(model_.nv));
    trunk_inertia_ = data_.Ig.inertia().matrix(); // .matix() or diagonal() matrix
}

template <typename T>
void RobotModel<T>::computeCoMMotion()
{
    // compute CoM position and velocity, Jacobian and Jacobian time derivative
    pinocchio::centerOfMass(model_, data_, xi_quat_, xidot_, xiddot_); // without xiddot, pddot_CoM_ is not computed
    p_CoM_ = data_.com[0];
    pdot_CoM_ = data_.vcom[0];
    pddot_CoM_ = data_.acom[0];

    pinocchio::jacobianCenterOfMass(model_, data_, xi_quat_);
    J_CoM_ = data_.Jcom;
    Jdot_CoM_.setZero();
}

template <typename T>
void RobotModel<T>::computeCentroidalDynamics()
{
    // Ref: https://github.com/stack-of-tasks/pinocchio/blob/master/unittest/centroidal-derivatives.cpp
    // compute Centroidal Dynamics // calculate Centroidal Momentum Matrix (CMM) and assign to variables
    // CoM position and velocity (already computed in computeCoMMotion)
    if (p_CoM_.norm() == 0 || pdot_CoM_.norm() == 0) {
        p_CoM_ = pinocchio::centerOfMass(model_, data_, xi_quat_, xidot_, true);
        pdot_CoM_ = data_.vcom[0];
    }

    // CMM (A_CoM_)
    pinocchio::computeCentroidalMap(model_, data_, xi_quat_);
    A_CoM_ = data_.Ag; // CMM (6 x model.nv)
    Ap_CoM_ = A_CoM_.block(0, 0, 3, model_.nv); // linear velocity part
    Ar_CoM_ = A_CoM_.block(3, 0, 3, model_.nv); // angular velocity part

    // CMM time derivative (Adot_CoM_)
    pinocchio::computeCentroidalMapTimeVariation(model_, data_, xi_quat_, xidot_);
    Adot_CoM_ = data_.dAg; // CMM time derivative
    Adotp_CoM_ = Adot_CoM_.block(0, 0, 3, model_.nv); // linear velocity time derivative
    Adotr_CoM_ = Adot_CoM_.block(3, 0, 3, model_.nv); // angular velocity time derivative
    // Jdot_CoM 계산
    Jdot_CoM_ = (1.0 / mass_) * Adotp_CoM_;

    // compute Centroidal Momentum and its time derivative
    pinocchio::computeCentroidalMomentum(model_, data_, xi_quat_, xidot_);
    h_CoM_ = data_.hg; // CoM based momentum (6 x 1, linear + angular)
    l_CoM_ = h_CoM_.segment(0, 3); // linear momentum
    k_CoM_ = h_CoM_.segment(3, 3); // angular momentum
    pinocchio::computeCentroidalMomentumTimeVariation(model_, data_, xi_quat_, xidot_, xiddot_);
    hdot_CoM_ = data_.dhg; // momentum time derivative
    ldot_CoM_ = hdot_CoM_.segment(0, 3); // linear momentum time derivative
    kdot_CoM_ = hdot_CoM_.segment(3, 3); // angular momentum time derivative
}

template <typename T>
void RobotModel<T>::computeEEKinematics(int frameIdx,
                                        Vec3<T> &pos, Vec3<T> &vel, Mat3<T> &Rot, 
                                        Vec3<T> &omega, D6Mat<T> &J, D6Mat<T> &Jdot) // output: pos, vel, Rot, omega, J, Jdot w.r.t to {I} frame
{
    pos.setZero();
    vel.setZero();
    Rot.setZero();
    omega.setZero();
    J.setZero();
    Jdot.setZero();

    const auto& frame_transform = data_.oMf[frameIdx];
    pos = frame_transform.translation();
    Rot = frame_transform.rotation();
    pinocchio::Motion twist = pinocchio::getFrameVelocity(model_, data_, frameIdx, pinocchio::LOCAL_WORLD_ALIGNED);
    vel = twist.linear();
    omega = twist.angular();

    // pinocchio::computeFrameJacobian(model_, data_, xi_quat_, frameIdx, pinocchio::LOCAL_WORLD_ALIGNED, J);
    pinocchio::getFrameJacobian(model_, data_, frameIdx, pinocchio::LOCAL_WORLD_ALIGNED, J);
    // J = J * pin_T.transpose();
    pinocchio::getFrameJacobianTimeVariation(model_, data_, frameIdx, pinocchio::LOCAL_WORLD_ALIGNED, Jdot);
    // Jdot = Jdot * pin_T.transpose();

    // vel = (J * pin_T.transpose()).topRows(3) * xidot_;
    // omega = (J * pin_T.transpose()).bottomRows(3) * xidot_;
}

template <typename T>
bool RobotModel<T>::initializeUpperBodyKinDyn(const std::string& subtree_joint_name,
                                              const std::string& orientation_frame_name)
{
    upper_body_kin_dyn_ready_ = false;

    if (!model_.existJointName(subtree_joint_name)) {
        std::cerr << "[ RobotModel ] Upper-body subtree joint not found: "
                  << subtree_joint_name << std::endl;
        return false;
    }
    if (!model_.existFrame(orientation_frame_name)) {
        std::cerr << "[ RobotModel ] Upper-body orientation frame not found: "
                  << orientation_frame_name << std::endl;
        return false;
    }

    upper_body_subtree_joint_id_ = model_.getJointId(subtree_joint_name);
    upper_body_orientation_frame_id_ = model_.getFrameId(orientation_frame_name);
    upper_body_kin_dyn_ready_ = true;
    return true;
}

template <typename T>
bool RobotModel<T>::computeUpperBodyKinDyn(const Eigen::VectorXd& xi_quat,
                                           const Eigen::VectorXd& xidot)
{
    if (!upper_body_kin_dyn_ready_) {
        return false;
    }
    if (xi_quat.size() != nq_ || xidot.size() != nv_) {
        std::cerr << "[ RobotModel ] State size mismatch for upper-body KinDyn: q/v="
                  << xi_quat.size() << "/" << xidot.size()
                  << ", model nq/nv=" << nq_ << "/" << nv_ << std::endl;
        return false;
    }

    setState(xi_quat, xidot);
    pinocchio::forwardKinematics(model_, data_, xi_quat_, xidot_);
    pinocchio::updateFramePlacements(model_, data_);
    pinocchio::computeJointJacobians(model_, data_, xi_quat_);

    pinocchio::jacobianCenterOfMass(model_, data_, xi_quat_, true);
    p_CoM_ = data_.com[0];
    pdot_CoM_ = data_.Jcom * xidot_;
    J_CoM_ = data_.Jcom;

    J_upper_body_com_.setZero(3, nv_);
    pinocchio::getJacobianSubtreeCenterOfMass(
        model_,
        data_,
        upper_body_subtree_joint_id_,
        J_upper_body_com_);
    upper_body_com_ = data_.com[upper_body_subtree_joint_id_];
    upper_body_com_vel_ = J_upper_body_com_ * xidot_;

    upper_body_quat_ = Quat<T>(data_.oMf[upper_body_orientation_frame_id_].rotation());
    if (upper_body_quat_.norm() > 1.0e-9) {
        upper_body_quat_.normalize();
    }

    D6Mat<T> J_torso = D6Mat<T>::Zero(6, nv_);
    pinocchio::getFrameJacobian(
        model_,
        data_,
        upper_body_orientation_frame_id_,
        pinocchio::LOCAL_WORLD_ALIGNED,
        J_torso);
    J_upper_body_ori_ = J_torso.template bottomRows<3>();

    left_hand_kin_ready_ = false;
    left_hand_pos_.setZero();
    left_hand_vel_.setZero();
    J_left_hand_pos_.setZero(3, nv_);
    if (!lhand_ee_idx_.empty()) {
        const pinocchio::FrameIndex left_hand_frame = lhand_ee_idx_.front();
        D6Mat<T> J_left_hand = D6Mat<T>::Zero(6, nv_);
        pinocchio::getFrameJacobian(
            model_,
            data_,
            left_hand_frame,
            pinocchio::LOCAL_WORLD_ALIGNED,
            J_left_hand);
        left_hand_pos_ = data_.oMf[left_hand_frame].translation();
        J_left_hand_pos_ = J_left_hand.template topRows<3>();
        left_hand_vel_ = J_left_hand_pos_ * xidot_;
        left_hand_kin_ready_ = true;
    }

    right_hand_kin_ready_ = false;
    right_hand_pos_.setZero();
    right_hand_vel_.setZero();
    J_right_hand_pos_.setZero(3, nv_);
    if (!rhand_ee_idx_.empty()) {
        const pinocchio::FrameIndex right_hand_frame = rhand_ee_idx_.front();
        D6Mat<T> J_right_hand = D6Mat<T>::Zero(6, nv_);
        pinocchio::getFrameJacobian(
            model_,
            data_,
            right_hand_frame,
            pinocchio::LOCAL_WORLD_ALIGNED,
            J_right_hand);
        right_hand_pos_ = data_.oMf[right_hand_frame].translation();
        J_right_hand_pos_ = J_right_hand.template topRows<3>();
        right_hand_vel_ = J_right_hand_pos_ * xidot_;
        right_hand_kin_ready_ = true;
    }

    pinocchio::crba(model_, data_, xi_quat_);
    M_mat_ = data_.M;
    M_mat_.template triangularView<Eigen::StrictlyLower>() =
        M_mat_.transpose().template triangularView<Eigen::StrictlyLower>();
    pinocchio::computeGeneralizedGravity(model_, data_, xi_quat_);
    g_vec_ = data_.g;
    pinocchio::nonLinearEffects(model_, data_, xi_quat_, xidot_);
    nle_ = data_.nle;
    gravity_torq_ = g_vec_;
    return true;
}

template <typename T>
pinocchio::FrameIndex RobotModel<T>::addOffsetFrame(const std::string& new_frame_name, const std::string& parent_frame_name, const Vec3<T>& offset)
{
    // Get parent frame index
    pinocchio::FrameIndex parent_frame_idx = model_.getFrameId(parent_frame_name);
    if (parent_frame_idx >= model_.nframes) {
        throw std::runtime_error("Invalid parent frame: " + parent_frame_name);
    }

    // Get parent joint index from the parent frame
    pinocchio::JointIndex parent_joint_idx = model_.frames[parent_frame_idx].parent;

    // Create offset placement
    pinocchio::SE3 offset_placement;
    offset_placement.translation() = offset;
    offset_placement.rotation().setIdentity();

    // Define new frame
    pinocchio::Frame offset_frame;
    offset_frame.name = new_frame_name;
    offset_frame.parent = parent_joint_idx;
    offset_frame.placement = offset_placement;
    offset_frame.type = pinocchio::OP_FRAME;
    offset_frame.previousFrame = parent_frame_idx;

    // Add frame to model
    pinocchio::FrameIndex new_frame_idx = model_.addFrame(offset_frame);

    // Reinitialize data_ to reflect the updated model
    data_ = pinocchio::Data(model_);
    pinocchio::updateFramePlacements(model_, data_);

    return new_frame_idx;
}

template <typename T>
void RobotModel<T>::computeZMP()
{   
    // calculate torque (use angular momentum time derivative, computed in computeCentroidalDynamics)
    Eigen::Vector3d tau_CoM = kdot_CoM_;  // simplified (full torque requires additional calculation)
    
    // Biped Walking Pattern Generation by using Preview Control of Zero-Moment Point, ICRA2003, Eq(8) and (9)
    // Eigen::Vector3d pddot_CoM = J_CoM_ * xiddot_ + Jdot_CoM_ * xidot_;  or directly compute through pinocchio, there is some issues in xiddot(numerical differentiation)
    zmp_.x() = p_CoM_.x() - (pddot_CoM_.x() * p_CoM_.z()) / gravity_;// + (tau_CoM.y() / (mass_ * g));
    zmp_.y() = p_CoM_.y() - (pddot_CoM_.y() * p_CoM_.z()) / gravity_;// - (tau_CoM.x() / (mass_ * g));
    zmp_.z() = 0.0;
}

template <typename T>
void RobotModel<T>::computeDCM()
{
    // Bipedal walking control based on Capture Point dynamics, IROS2011, Eq(7)
    // for now, p_CoM.z() is not fixed. which be against the assumption of LIPM model
    double omega;
    omega  = sqrt(gravity_ / p_CoM_.z());
    dcm_.x() = p_CoM_.x() + (pdot_CoM_.x() / omega);
    dcm_.y() = p_CoM_.y() + (pdot_CoM_.y() / omega);
    dcm_.z() = 0.0;
}


template <typename T>
void RobotModel<T>::initializeMatrices()
{
    // should I set the size from nq_ and nv_ ? or directly from defintion of g1 robot?
    // maybe for future extension, it's better to set the size from nq_ and nv_
    // but for now, it's better to set the size from definition of g1 robot

    xi_quat_ = DVec<T>::Zero(nq_);
    xidot_ = DVec<T>::Zero(nv_);
    xidot_tmp_ = DVec<T>::Zero(nv_);
    xiddot_ = DVec<T>::Zero(nv_);

    jpos_ = DVec<T>::Zero(nj_);
    jvel_ = DVec<T>::Zero(nj_);
    jacc_ = DVec<T>::Zero(nj_);

    p_B_.setZero();
    pdot_B_.setZero();
    R_B_.setZero();
    euler_B_.setZero();
    varphi_B_.setZero();
    omega_B_ = Vec3<T>::Zero();
    omegaDot_B_ = Vec3<T>::Zero();

    J_B_ = D6Mat<T>::Zero(6, nv_);
    Jp_B_ = D3Mat<T>::Zero(3, nv_);
    Jr_B_ = D3Mat<T>::Zero(3, nv_);

    Jdot_B_ = D6Mat<T>::Zero(6, nv_);
    Jdotp_B_ = D3Mat<T>::Zero(3, nv_);
    Jdotr_B_ = D3Mat<T>::Zero(3, nv_);

    p_CoM_.setZero();
    pdot_CoM_.setZero();
    J_CoM_ = D3Mat<T>::Zero(3, nv_);
    Jdot_CoM_ = D3Mat<T>::Zero(3, nv_);
    upper_body_com_.setZero();
    upper_body_com_vel_.setZero();
    upper_body_quat_.setIdentity();
    J_upper_body_com_ = D3Mat<T>::Zero(3, nv_);
    J_upper_body_ori_ = D3Mat<T>::Zero(3, nv_);
    left_hand_kin_ready_ = false;
    left_hand_pos_.setZero();
    left_hand_vel_.setZero();
    J_left_hand_pos_ = D3Mat<T>::Zero(3, nv_);
    right_hand_kin_ready_ = false;
    right_hand_pos_.setZero();
    right_hand_vel_.setZero();
    J_right_hand_pos_ = D3Mat<T>::Zero(3, nv_);
    gravity_torq_ = DVec<T>::Zero(nv_);

    zmp_.setZero();
    dcm_.setZero();
    dcm_local_.setZero();

    pin_T = DMat<T>::Identity(nv_, nv_);
}

template class RobotModel<double>;
