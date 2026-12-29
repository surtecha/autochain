#pragma once

#include "engine.hpp"
#include <arm_fp16.h>
#include <memory>
#include <vector>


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


inline std::shared_ptr<Node> relu(const std::shared_ptr<Node>& a) {
    std::shared_ptr<Node> out = std::make_shared<Node>(
        a->data.cwiseMax(0.0f),
        std::vector<std::shared_ptr<Node>> {a},
        "relu"
    );

    out -> _backward = [a, output=out.get()]() {
        a->grad.array() += output->grad.array() * (a->data.array() > 0.0f).cast<float>();
    };
    
    return out;
}