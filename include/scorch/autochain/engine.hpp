#pragma once

#include <stack>
#include <unordered_set>

#include <scorch/autochain/node.hpp>

namespace scorch::autochain {
    inline void topologicalSort(Node* node, std::stack<Node*>& stk, std::unordered_set<Node*>& visited) {
        if (visited.find(node) == visited.end()) {
            visited.insert(node);
    
            for (std::shared_ptr<Node>& parent : node->parents) {
                topologicalSort(parent.get(), stk, visited);
            }
    
            stk.push(node);
        }
    }
    
    inline void backward(Node* node) {
        if (!node || !node->requires_grad)
            return;
        
        std::stack<Node*> topo;
        std::unordered_set<Node*> visited;

        topologicalSort(node, topo, visited);

        for (Node* current : visited) {
            if (!current->parents.empty()) {
                current->grad.setZero();
            }
        }
    
        node->grad.array() += 1.0f;
    
        while (!topo.empty()) {
            Node* current = topo.top();
            topo.pop();
    
            if (current->_backward && current->requires_grad) {
                current->_backward();
            }
        }
    }
}