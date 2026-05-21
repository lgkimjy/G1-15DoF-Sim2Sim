#pragma once

#include <algorithm>
#include <cassert>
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


// First-order low pass filter with directly supplied alpha.
// alpha = 1.0 passes the current value through, alpha = 0.0 keeps the previous value.
template <typename CurrentDerived, typename PreviousDerived>
typename CurrentDerived::PlainObject LowPassFilter(
    const Eigen::MatrixBase<CurrentDerived>& current,
    const Eigen::MatrixBase<PreviousDerived>& previous,
    double alpha)
{
    using Scalar = typename CurrentDerived::Scalar;

    assert(current.rows() == previous.rows());
    assert(current.cols() == previous.cols());

    const double bounded_alpha = std::isfinite(alpha) ? std::clamp(alpha, 0.0, 1.0) : 1.0;
    const Scalar a = static_cast<Scalar>(bounded_alpha);
    return (a * current.derived() + (Scalar(1) - a) * previous.derived()).eval();
}
