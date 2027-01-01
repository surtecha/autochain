#pragma once

#include <random>
#include <scorch/core/tensor.hpp>

namespace scorch {
    inline Tensor zeros(Eigen::Index rows, Eigen::Index cols, bool requires_grad=false) {
        Eigen::MatrixXf data = Eigen::MatrixXf::Zero(rows, cols);
        return Tensor(data, requires_grad);
    }

    
    inline Tensor ones(Eigen::Index rows, Eigen::Index cols, bool requires_grad=false) {
        Eigen::MatrixXf data = Eigen::MatrixXf::Ones(rows, cols);
        return Tensor(data, requires_grad);
    }

    
    inline Tensor full(Eigen::Index rows, Eigen::Index cols, float value, bool requires_grad=false) {
        Eigen::MatrixXf data = Eigen::MatrixXf::Constant(rows, cols, value);
        return Tensor(data, requires_grad);
    }

    
    inline Tensor rand(Eigen::Index rows, Eigen::Index cols, bool requires_grad=false) {
        static std::mt19937 generator(std::random_device{}());
        std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
    
        Eigen::MatrixXf data(rows, cols);
    
        for (Eigen::Index i = 0; i < data.size(); ++i) {
            data(i) = distribution(generator);
        }
    
        return Tensor(data, requires_grad);
    }

    
    inline Tensor randn(Eigen::Index rows, Eigen::Index cols, bool requires_grad=false) {
        static std::mt19937 generator(std::random_device{}());
        std::normal_distribution<float> distribution(0.0f, 1.0f);
    
        Eigen::MatrixXf data(rows, cols);
    
        for (Eigen::Index i = 0; i < data.size(); ++i) {
            data(i) = distribution(generator);
        }
    
        return Tensor(data, requires_grad);
    }
}