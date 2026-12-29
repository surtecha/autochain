#pragma once

#include "engine.hpp"
#include <arm_fp16.h>
#include <memory>
#include <vector>


// Addition
inline std::shared_ptr<Node> operator+(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        a->data + b->data,
        std::vector<std::shared_ptr<Node>> {a, b},
        "+"
    ); 

    out->_backward = [a, b, output=out.get()]() {
        a->grad += output->grad;
        b->grad += output->grad;
    };
    
    return out;
}


// Summation
inline std::shared_ptr<Node> sum(const std::shared_ptr<Node>& a) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        Eigen::MatrixXf::Constant(1, 1, a->data.sum()),
        std::vector<std::shared_ptr<Node>> {a},
        "sum"
    );

    out->_backward = [a, output=out.get()]() {
        a->grad.array() += output->grad(0, 0);
    };

    return out;
}


// Matrix Multiplication
inline std::shared_ptr<Node> operator*(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        a->data * b->data,
        std::vector<std::shared_ptr<Node>> {a, b},
        "*"
    ); 

    out->_backward = [a, b, output=out.get()]() {
        a->grad += output->grad * b->data.transpose();
        b->grad += a->data.transpose() * output->grad;
    };
    
    return out;
}


// Scalar Multiplication
inline std::shared_ptr<Node> operator*(const std::shared_ptr<Node>& a, float scalar) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        a->data * scalar,
        std::vector<std::shared_ptr<Node>> {a},
        "*"
    ); 

    out->_backward = [a, scalar, output=out.get()]() {
        a->grad += output->grad * scalar;
    };
    
    return out;
}


// Element-wise Multiplication
inline std::shared_ptr<Node> mul(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        a->data.cwiseProduct(b->data),
        std::vector<std::shared_ptr<Node>> {a, b},
        "mul"
    );

    out->_backward = [a, b, output=out.get()]() {
        a->grad += output->grad.cwiseProduct(b->data);
        b->grad += output->grad.cwiseProduct(a->data);
    };

    return out;
}


// Exponentiation
inline std::shared_ptr<Node> pow(const std::shared_ptr<Node>& a, float exponent) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        a->data.array().pow(exponent).matrix(),
        std::vector<std::shared_ptr<Node>> {a},
        "pow"
    );

    out->_backward = [a, exponent, output=out.get()]() {
        if (exponent == 0.0f) return;
        
        a->grad.array() += output->grad.array() * (exponent * a->data.array().pow(exponent - 1));
    };

    return out;
}


// ReLU
inline std::shared_ptr<Node> relu(const std::shared_ptr<Node>& a) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        a->data.cwiseMax(0.0f),
        std::vector<std::shared_ptr<Node>> {a},
        "relu"
    );

    out->_backward = [a, output=out.get()]() {
        a->grad.array() += output->grad.array() * (a->data.array() > 0.0f).cast<float>();
    };
    
    return out;
}


// Sigmoid
inline std::shared_ptr<Node> sigmoid(const std::shared_ptr<Node>& a) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        (1.0f / (1.0f + (-a->data.array()).exp())).matrix(),
        std::vector<std::shared_ptr<Node>> {a},
        "sigmoid"
    );

    out->_backward = [a, output=out.get()]() {
        a->grad.array() += output->grad.array() * (output->data.array() * (1.0f - output->data.array()));
    };

    return out;
}


// Tanh
inline std::shared_ptr<Node> tanh(const std::shared_ptr<Node>& a) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        a->data.array().tanh().matrix(),
        std::vector<std::shared_ptr<Node>> {a},
        "tanh"
    );

    out->_backward = [a, output=out.get()]() {
        a->grad.array() += output->grad.array() * (1.0f - output->data.array().square());
    };

    return out;
}


// Bias Broadcasting
inline std::shared_ptr<Node> addBias(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        a->data.rowwise() + b->data.row(0),
        std::vector<std::shared_ptr<Node>> {a, b},
        "addBias"
    );

    out->_backward = [a, b, output=out.get()]() {
        a->grad += output->grad;
        b->grad += output->grad.colwise().sum();
    };

    return out;
}
