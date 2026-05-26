#ifndef __DECOMPOSED_WBC_HPP__
#define __DECOMPOSED_WBC_HPP__

#include <Eigen/Dense>
#include <qpOASES.hpp>

class DecomposedWBC {
public:
    struct Weights {
        double task = 1.0;
        double qddot_ref = 1.0;
        double tau = 1e-3;
        double regularization = 1e-8;
    };

    struct Solution {
        Eigen::VectorXd qddot;
        Eigen::VectorXd tau;
        bool solved = false;
        qpOASES::returnValue status = qpOASES::RET_QP_NOT_SOLVED;
    };

    DecomposedWBC(int qddot_dim, int tau_dim);

    void setWeights(const Weights& weights);

    Solution solve(const Eigen::MatrixXd& M,
                   const Eigen::VectorXd& h,
                   const Eigen::MatrixXd& J_task,
                   const Eigen::MatrixXd& Jdot_task,
                   const Eigen::VectorXd& qdot,
                   const Eigen::VectorXd& xddot_d,
                   const Eigen::VectorXd& qddot_ref) const;

private:
    int qddot_dim_ = 0;
    int tau_dim_ = 0;
    int num_decision_vars_ = 0;
    Weights weights_;
};

#endif
