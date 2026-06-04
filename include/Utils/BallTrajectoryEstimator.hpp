#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <vector>

namespace pingpong
{

struct BallState {
    Eigen::Vector3d pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d vel = Eigen::Vector3d::Zero();
    double time = 0.0;
    bool valid = false;
};

class BallTrajectoryEstimator {
public:
    void setGravity(const Eigen::Vector3d& gravity) { gravity_ = gravity; }

    void reset(const Eigen::Vector3d& pos,
               const Eigen::Vector3d& vel,
               double time)
    {
        state_.pos = pos;
        state_.vel = vel;
        state_.time = time;
        state_.valid = true;
        has_previous_measurement_ = false;
    }

    void observe(const Eigen::Vector3d& pos, double time)
    {
        if (!state_.valid || !has_previous_measurement_) {
            state_.pos = pos;
            state_.vel.setZero();
            state_.time = time;
            state_.valid = true;
            previous_measurement_ = pos;
            previous_measurement_time_ = time;
            has_previous_measurement_ = true;
            return;
        }

        const double dt = std::max(1.0e-6, time - previous_measurement_time_);
        state_.vel = (pos - previous_measurement_) / dt;
        state_.pos = pos;
        state_.time = time;
        state_.valid = true;
        previous_measurement_ = pos;
        previous_measurement_time_ = time;
    }

    BallState predict(double query_time) const
    {
        if (!state_.valid) {
            return state_;
        }

        BallState predicted = state_;
        const double dt = std::max(0.0, query_time - state_.time);
        predicted.pos = state_.pos + state_.vel * dt + 0.5 * gravity_ * dt * dt;
        predicted.vel = state_.vel + gravity_ * dt;
        predicted.time = query_time;
        return predicted;
    }

    std::vector<Eigen::Vector3d> predictHorizon(double start_time,
                                                double horizon,
                                                double dt) const
    {
        std::vector<Eigen::Vector3d> points;
        if (!state_.valid || horizon <= 0.0 || dt <= 0.0) {
            return points;
        }

        const int count = static_cast<int>(horizon / dt) + 1;
        points.reserve(std::max(0, count));
        for (int i = 0; i < count; ++i) {
            points.push_back(predict(start_time + dt * i).pos);
        }
        return points;
    }

    const BallState& state() const { return state_; }
    bool valid() const { return state_.valid; }

private:
    BallState state_;
    Eigen::Vector3d gravity_{0.0, 0.0, -9.81};
    Eigen::Vector3d previous_measurement_ = Eigen::Vector3d::Zero();
    double previous_measurement_time_ = 0.0;
    bool has_previous_measurement_ = false;
};

} // namespace pingpong
