#pragma once

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

template <typename Derived>
Eigen::Matrix<typename Derived::Scalar, 3, 1> Rot2EulZXY(const Eigen::MatrixBase<Derived>& R)
{
    using Scalar = typename Derived::Scalar;

    const Scalar roll = std::asin(std::clamp(R(2, 1), Scalar(-1), Scalar(1)));
    const Scalar cos_roll = std::cos(roll);

    Scalar yaw = Scalar(0);
    Scalar pitch = Scalar(0);
    if (std::abs(cos_roll) > Scalar(1.0e-9)) {
        yaw = std::atan2(-R(0, 1), R(1, 1));
        pitch = std::atan2(-R(2, 0), R(2, 2));
    }

    Eigen::Matrix<Scalar, 3, 1> eul;
    eul << yaw, roll, pitch;
    return eul;
}


// Low Pass Filter that can provide varying alpha based on the time step and a cutoff frequency
template <typename Derived>
Eigen::Matrix<typename Derived::Scalar, Derived::RowsAtCompileTime, 1> LowPassFilter(const Eigen::MatrixBase<Derived>& current, const Eigen::MatrixBase<Derived>& previous, double dt, double cutoff_freq)
{
    using Scalar = typename Derived::Scalar;

    if (cutoff_freq <= Scalar(0)) {
        return current;
    }

    const Scalar alpha = dt / (dt + Scalar(1) / (2 * M_PI * cutoff_freq));
    return alpha * current + (Scalar(1) - alpha) * previous;
}

// Low Pass Filter that can provide varying alpha by manually giving directly 
template <typename Derived>
Eigen::Matrix<double, Derived::RowsAtCompileTime, 1> LowPassFilter(const Eigen::MatrixBase<Derived>& current, const Eigen::MatrixBase<Derived>& previous, double alpha)
{
    return alpha * current + (1 - alpha) * previous;
}

// Critical Damping Second-Order Filter
template <typename Derived>
Eigen::Matrix<typename Derived::Scalar, Derived::RowsAtCompileTime, 1> CD2OSFilter(const Eigen::MatrixBase<Derived>& current, const Eigen::MatrixBase<Derived>& previous, const Eigen::MatrixBase<Derived>& previous_derivative, double dt, double cutoff_freq)
{
    using Scalar = typename Derived::Scalar;

    if (cutoff_freq <= Scalar(0)) {
        return current;
    }

    const Scalar omega_n = 2 * M_PI * cutoff_freq;
    const Scalar alpha = 1.0 / (omega_n * dt);
    const Scalar beta = 1.0 / (omega_n * omega_n * dt * dt);

    Eigen::Matrix<Scalar, Derived::RowsAtCompileTime, 1> filtered = (alpha * alpha * current + 2 * alpha * previous_derivative + beta * previous) / (alpha * alpha + 2 * alpha + beta);
    return filtered;
}