#pragma once

#include <autochain/engine.hpp>

namespace autochain {
    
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
}
