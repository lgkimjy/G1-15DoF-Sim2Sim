#pragma once

#include <Eigen/Dense>

template <typename T>
using Vec3 = Eigen::Matrix<T, 3, 1>;

template <typename T>
using Vec6 = Eigen::Matrix<T, 6, 1>;

template <typename T>
using Mat3 = Eigen::Matrix<T, 3, 3>;

template <typename T>
using DVec = Eigen::Matrix<T, Eigen::Dynamic, 1>;

template <typename T>
using DMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

template <typename T>
using D3Mat = Eigen::Matrix<T, 3, Eigen::Dynamic>;

template <typename T>
using D6Mat = Eigen::Matrix<T, 6, Eigen::Dynamic>;

template <typename T>
using Quat = Eigen::Quaternion<T>;
