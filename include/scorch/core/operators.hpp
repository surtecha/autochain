#pragma once

#include <scorch/core/tensor.hpp>
#include <scorch/autochain/grad_mode.hpp>
#include <scorch/autochain/node.hpp>
#include <scorch/autochain/engine.hpp>
#include <stdexcept>

namespace scorch {

    // Addition
    inline Tensor operator+(const Tensor& a, const Tensor& b) {
        if (a.shape() != b.shape())
            throw std::invalid_argument("Tensor shapes must match");
    
        Eigen::MatrixXf data = a.data() + b.data();
    
        if (!autochain::is_grad_enabled() || (!a.requires_grad() && !b.requires_grad()))
            return Tensor(data);
    
        auto lhs = a.getNode();
        auto rhs = b.getNode();
    
        auto out = std::make_shared<autochain::Node>(
            data, std::vector<std::shared_ptr<autochain::Node>> {lhs, rhs}, "+"
        );
    
        out->requires_grad = true;
    
        out->_backward = [lhs, rhs, output = out.get()]() {
            if (lhs->requires_grad) 
                lhs->grad += output->grad;

            if (rhs->requires_grad) 
                rhs->grad += output->grad;
        };
    
        return Tensor(out);
    }

    
    // Summation
    inline Tensor sum(const Tensor& a) {

        Eigen::MatrixXf data = Eigen::MatrixXf::Constant(1, 1, a.data().sum());

        if (!autochain::is_grad_enabled() || !a.requires_grad())
            return Tensor(data);

        auto lhs = a.getNode();

        auto out = std::make_shared<autochain::Node>(
            data, std::vector<std::shared_ptr<autochain::Node>>{lhs}, "sum"
        );

        out->requires_grad = true;
        
        out->_backward = [lhs, output = out.get()]() {
            if (lhs->requires_grad)
                lhs->grad.array() += output->grad(0, 0);
        };

        return Tensor(out);
    }


    // Matrix Multiplication
    inline Tensor operator*(const Tensor& a, const Tensor& b) {
        if (a.data().cols() != b.data().rows())
            throw std::invalid_argument("Incompatible matrix dimensions");

        Eigen::MatrixXf data = a.data() * b.data();

        if (!autochain::is_grad_enabled() || (!a.requires_grad() && !b.requires_grad()))
            return Tensor(data);

        auto lhs = a.getNode();
        auto rhs = b.getNode();

        auto out = std::make_shared<autochain::Node>(
            data, std::vector<std::shared_ptr<autochain::Node>> {lhs, rhs}, "*"
        );

        out->requires_grad = true;

        out->_backward = [lhs, rhs, output = out.get()]() {
            if (lhs->requires_grad) 
                lhs->grad += output->grad * rhs->data.transpose();

            if (rhs->requires_grad) 
                rhs->grad += lhs->data.transpose() * output->grad;
        };

        return Tensor(out);
    }


    // Scalar Multiplication
    inline Tensor operator*(const Tensor& a, float scalar) {

        Eigen::MatrixXf data = a.data() * scalar;

        if (!autochain::is_grad_enabled() || !a.requires_grad())
            return Tensor(data);

        auto lhs = a.getNode();

        auto out = std::make_shared<autochain::Node>(
            data, std::vector<std::shared_ptr<autochain::Node>> {lhs}, "*"
        );

        out->requires_grad = true;

        out->_backward = [lhs, scalar, output = out.get()]() {
            if (lhs->requires_grad)
                lhs->grad += output->grad * scalar;
        };

        return Tensor(out);
    }


    // Element-wise Multiplication
    inline Tensor mul(const Tensor& a, const Tensor& b) {
        if (a.shape() != b.shape())
            throw std::invalid_argument("Incompatible matrix dimensions");

        Eigen::MatrixXf data = a.data().cwiseProduct(b.data());
        
        if (!autochain::is_grad_enabled() || (!a.requires_grad() && !b.requires_grad()))
            return Tensor(data);

        auto lhs = a.getNode();
        auto rhs = b.getNode();

        auto out = std::make_shared<autochain::Node>(
            data, std::vector<std::shared_ptr<autochain::Node>> {lhs, rhs}, "mul"
        );

        out->requires_grad = true;

        out->_backward = [lhs, rhs, output = out.get()]() {
            if (lhs->requires_grad) 
                lhs->grad += output->grad.cwiseProduct(rhs->data);

            if (rhs->requires_grad) 
                rhs->grad += output->grad.cwiseProduct(lhs->data);
        };
        
        return Tensor(out);
    }
    

    // Exponentiation
    inline Tensor pow(const Tensor& a, float exponent) {

        Eigen::MatrixXf data = a.data().array().pow(exponent);

        if (!autochain::is_grad_enabled() || !a.requires_grad())
            return Tensor(data);

        auto lhs = a.getNode();

        auto out = std::make_shared<autochain::Node>(
            data, std::vector<std::shared_ptr<autochain::Node>> {lhs}, "pow"
        );

        out->requires_grad = true;

        out->_backward = [lhs, exponent, output = out.get()]() {
            if (exponent != 0.0f && lhs->requires_grad)
                lhs->grad.array() += output->grad.array() * (exponent * lhs->data.array().pow(exponent - 1));
        };

        return Tensor(out);
    }


    // Bias Broadcasting
    inline Tensor addBias(const Tensor& a, const Tensor& b) {
        if (b.data().rows() != 1 || a.data().cols() != b.data().cols())
            throw std::invalid_argument("Incompatible bias dimensions");

        Eigen::MatrixXf data = a.data().rowwise() + b.data().row(0);
        
        if (!autochain::is_grad_enabled() || (!a.requires_grad() && !b.requires_grad()))
            return Tensor(data);

        auto lhs = a.getNode();
        auto rhs = b.getNode();

        auto out = std::make_shared<autochain::Node>(
            data, std::vector<std::shared_ptr<autochain::Node>> {lhs, rhs}, "addBias"
        );

        out->requires_grad = true;

        out->_backward = [lhs, rhs, output = out.get()]() {
            if (lhs->requires_grad) 
                lhs->grad += output->grad;

            if (rhs->requires_grad) 
                rhs->grad += output->grad.colwise().sum();
        };
        
        return Tensor(out);
    }
}
