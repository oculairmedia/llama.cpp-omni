#pragma once

#include <cstdint>
#include <mutex>

// Serialize wire writes with cancellation so an already queued callback cannot
// emit stale PCM after the cancellation acknowledgement.
class speech_turn_gate {
public:
    using id = std::uint64_t;
    id begin() {
        std::lock_guard<std::mutex> lock(mutex_);
        return active_ ? active_ : (active_ = ++sequence_);
    }
    template<class Send> bool deliver(id origin, bool final, Send send) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!origin || origin != active_) return false;
        send();
        if (final) active_ = 0;
        return true;
    }
    template<class Ack> bool cancel(id origin, Ack ack) {
        return deliver(origin, true, ack);
    }
private:
    std::mutex mutex_;
    id sequence_ = 0, active_ = 0;
};
