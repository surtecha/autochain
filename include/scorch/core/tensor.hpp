#pragma once

#include <memory>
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

        std::shared_ptr<autochain::Node> getNode() const {
            return this->node;
        }
        
        Eigen::MatrixXf& data() {
            return node->data;
        }

        const Eigen::MatrixXf& data() const {
            return node->data;
        }

        Eigen::MatrixXf& grad() {
            return node->grad;
        }

        std::pair<Eigen::Index, Eigen::Index> shape() const {
            return {node->data.rows(), node->data.cols()};
        }

        Eigen::Index size() const {
            return node->data.size();
        }

        bool requires_grad() const {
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
