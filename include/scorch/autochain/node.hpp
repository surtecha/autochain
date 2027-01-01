#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace scorch::autochain {
    class Node {
    public:
        Eigen::MatrixXf data;
        Eigen::MatrixXf grad;
        std::vector<std::shared_ptr<Node>> parents;
        std::string op;
        std::function<void()> _backward;
        bool requires_grad;
    
        Node(
            Eigen::MatrixXf data,
            std::vector<std::shared_ptr<Node>> parents = {},
            std::string op = "",
            std::function<void()> _backward = {},
            bool requires_grad = false
        )
        {
            this->data = data;
            this->grad.setZero(data.rows(), data.cols());
            this->parents = parents;
            this->op = op;
            this->_backward = _backward;
            this->requires_grad = requires_grad;
        }
    };
}