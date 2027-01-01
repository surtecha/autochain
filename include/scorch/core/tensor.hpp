#pragma once

#include <stdexcept>
#include <scorch/autochain/node.hpp>
#include <scorch/autochain/engine.hpp>

namespace scorch {
    class Tensor {
    private:
        std::shared_ptr<autochain::Node> node;

    public:        
        Tensor(Eigen::MatrixXf data, bool requires_grad=false) {
            this->node = std::make_shared<autochain::Node>(data);
            this->node->requires_grad = requires_grad;
        }

        Tensor(std::shared_ptr<autochain::Node> node) {
            if (!node)
                throw std::invalid_argument("Node cannot be null");
            this->node = node;
        }

        Eigen::MatrixXf& data() {
            return node->data;
        }

        Eigen::MatrixXf& grad() {
            return node->grad;
        }

        const std::pair<Eigen::Index, Eigen::Index> shape() {
            return {node->data.rows(), node->data.cols()};
        }

        const Eigen::Index size() {
            return node->data.size();
        }

        const bool requires_grad() {
            return node->requires_grad;
        }

        void backward() {
            autochain::backward(node.get());
        }

        void zero_grad() {
            node->grad.setZero();
        }
    };
}
