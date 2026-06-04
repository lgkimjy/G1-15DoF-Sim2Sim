#include "Controller/Hybrid/decomposed_wbc.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <qpOASES.hpp>

namespace {
double sqrtWeight(double weight)
{
    return std::sqrt(std::max(0.0, weight));
}
}

DecomposedWBC::DecomposedWBC(int qddot_dim, int tau_dim)
    : qddot_dim_(qddot_dim),
      tau_dim_(tau_dim),
      num_decision_vars_(qddot_dim + tau_dim)
{
    if (qddot_dim_ <= 0 || tau_dim_ <= 0) {
        throw std::invalid_argument("[ DecomposedWBC ] qddot_dim and tau_dim must be positive.");
    }
}

void DecomposedWBC::setWeights(const Weights& weights)
{
    weights_ = weights;
}

/*
    decision variables: qddot_upp, tau_upp
    objective: min || Jdot_task(decompose upper body) * qdot_upp + J_task(decompose upper body) * qddot_upp - xddot_d || 
    + || qddot_upp_ref - qddot_upp || + ||tau_upp||

    s.t. decomposed full-body dynamics : M * qddot_upp + h = tau_upp
    where, qddot_upp_ref = Kp * (q_policy^d - q_policy) - Kd * (qdot)
*/

DecomposedWBC::Solution DecomposedWBC::solve(const Eigen::MatrixXd& M,
                                             const Eigen::VectorXd& h,
                                             const Eigen::MatrixXd& J_task,
                                             const Eigen::MatrixXd& Jdot_task,
                                             const Eigen::VectorXd& qdot,
                                             const Eigen::VectorXd& xddot_d,
                                             const Eigen::VectorXd& qddot_ref) const
{
    if (M.rows() != tau_dim_ || M.cols() != qddot_dim_) {
        throw std::invalid_argument("[ DecomposedWBC ] M must be tau_dim x qddot_dim.");
    }
    if (h.size() != tau_dim_) {
        throw std::invalid_argument("[ DecomposedWBC ] h must have tau_dim elements.");
    }
    if (J_task.cols() != qddot_dim_ || Jdot_task.rows() != J_task.rows() || Jdot_task.cols() != qddot_dim_) {
        throw std::invalid_argument("[ DecomposedWBC ] J_task and Jdot_task dimensions are inconsistent.");
    }
    if (qdot.size() != qddot_dim_ || xddot_d.size() != J_task.rows() || qddot_ref.size() != qddot_dim_) {
        throw std::invalid_argument("[ DecomposedWBC ] qdot, xddot_d, or qddot_ref dimensions are inconsistent.");
    }

    const int task_dim = static_cast<int>(J_task.rows());
    if (task_dim == 0 || weights_.task <= 0.0) {
        Solution solution;
        solution.solved = true;
        solution.status = static_cast<int>(qpOASES::SUCCESSFUL_RETURN);
        solution.qddot = qddot_ref;
        solution.tau = M * qddot_ref + h;
        return solution;
    }

    const int cost_rows = task_dim + qddot_dim_ + tau_dim_ + num_decision_vars_;
    Eigen::MatrixXd A_cost = Eigen::MatrixXd::Zero(cost_rows, num_decision_vars_);
    Eigen::VectorXd b_cost = Eigen::VectorXd::Zero(cost_rows);

    int row = 0;
    const double w_task = sqrtWeight(weights_.task);
    A_cost.block(row, 0, task_dim, qddot_dim_) = w_task * J_task;
    b_cost.segment(row, task_dim) = w_task * (xddot_d - Jdot_task * qdot);
    row += task_dim;

    const double w_qddot_ref = sqrtWeight(weights_.qddot_ref);
    A_cost.block(row, 0, qddot_dim_, qddot_dim_) = w_qddot_ref * Eigen::MatrixXd::Identity(qddot_dim_, qddot_dim_);
    b_cost.segment(row, qddot_dim_) = w_qddot_ref * qddot_ref;
    row += qddot_dim_;

    const double w_tau = sqrtWeight(weights_.tau);
    A_cost.block(row, qddot_dim_, tau_dim_, tau_dim_) = w_tau * Eigen::MatrixXd::Identity(tau_dim_, tau_dim_);
    row += tau_dim_;

    const double w_reg = sqrtWeight(weights_.regularization);
    A_cost.block(row, 0, num_decision_vars_, num_decision_vars_) = w_reg * Eigen::MatrixXd::Identity(num_decision_vars_, num_decision_vars_);

    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> H = A_cost.transpose() * A_cost;
    Eigen::VectorXd g = -A_cost.transpose() * b_cost;

    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> A_eq(tau_dim_, num_decision_vars_);
    A_eq.setZero();
    A_eq.block(0, 0, tau_dim_, qddot_dim_) = M;
    A_eq.block(0, qddot_dim_, tau_dim_, tau_dim_) = -Eigen::MatrixXd::Identity(tau_dim_, tau_dim_);

    Eigen::VectorXd eq_bound = -h;

    qpOASES::QProblem qp_problem(num_decision_vars_, tau_dim_);
    qpOASES::Options options;
    options.setToMPC();
    options.printLevel = qpOASES::PL_NONE;
    options.enableEqualities = qpOASES::BT_TRUE;
    qp_problem.setOptions(options);

    int n_wsr = 100;
    Solution solution;
    const qpOASES::returnValue status =
        qp_problem.init(H.data(), g.data(), A_eq.data(),
                        nullptr, nullptr, eq_bound.data(), eq_bound.data(), n_wsr);
    solution.status = static_cast<int>(status);
    solution.solved = (status == qpOASES::SUCCESSFUL_RETURN && qp_problem.isSolved());
    solution.qddot = Eigen::VectorXd::Zero(qddot_dim_);
    solution.tau = Eigen::VectorXd::Zero(tau_dim_);

    if (!solution.solved) {
        std::cerr << "[ DecomposedWBC ] QP failed. status=" << solution.status << std::endl;
        return solution;
    }

    Eigen::VectorXd qp_sol(num_decision_vars_);
    qp_problem.getPrimalSolution(qp_sol.data());
    solution.qddot = qp_sol.head(qddot_dim_);
    solution.tau = qp_sol.tail(tau_dim_);

    return solution;
}
