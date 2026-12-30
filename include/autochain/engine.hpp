#pragma once

#include <functional>
#include <memory>
#include <stack>
#include <string>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>

namespace autochain {
    class Node {
    public:
        Eigen::MatrixXf data;
        Eigen::MatrixXf grad;
        std::vector<std::shared_ptr<Node>> parents;
        std::string op;
        std::function<void()> _backward;
    
        Node(
            Eigen::MatrixXf data,
            std::vector<std::shared_ptr<Node>> parents = {},
            std::string op = "",
            std::function<void()> _backward = {}
        )
        {
            this->data = data;
            this->grad.setZero(data.rows(), data.cols());
            this->parents = parents;
            this->op = op;
            this->_backward = _backward;
        }
    
        void topologicalSort(Node* node, std::stack<Node*>& stk, std::unordered_set<Node*>& visited) {
            if (visited.find(node) == visited.end()) {
                visited.insert(node);
    
                for (std::shared_ptr<Node>& parent : node->parents) {
                    topologicalSort(parent.get(), stk, visited);
                }
    
                stk.push(node);
            }
        }
    
        void backward() {
            std::stack<Node*> topo;
            std::unordered_set<Node*> visited;
    
            topologicalSort(this, topo, visited);
    
            this->grad.setOnes(data.rows(), data.cols());
    
            while (!topo.empty()) {
                Node* node = topo.top();
                topo.pop();
    
                if (node->_backward) {
                    node->_backward();
                }
            }
        }
    };
}
