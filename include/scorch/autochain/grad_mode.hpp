#pragma once

namespace scorch::autochain {
    inline bool grad_enabled = true;

    inline bool is_grad_enabled() {
        return grad_enabled;
    }

    inline void set_grad_enabled(bool enabled) {
        grad_enabled = enabled;
    } 
    
    class NoGradGuard {
    private:
        bool previous_state;

    public:
        NoGradGuard() {
            this->previous_state = is_grad_enabled();
            set_grad_enabled(false);
        }
        
        ~NoGradGuard() {
            set_grad_enabled(this->previous_state);
        }
        
    };
}