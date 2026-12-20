// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace xe2 {

// Fixed worker threads for NVMe cold reads. Created once per engine; run() hands out indices 0..n-1 to the
// workers and blocks until every task finished (or one threw: the rest are skipped and the first error is
// rethrown). Workers never touch Level Zero. One caller at a time.
class ColdReadPool {
public:
    explicit ColdReadPool(size_t threads) {
        workers_.reserve(threads);
        for (size_t i = 0; i < threads; ++i) workers_.emplace_back([this] { loop(); });
    }
    ~ColdReadPool() {
        {
            std::lock_guard<std::mutex> g(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    ColdReadPool(const ColdReadPool&) = delete;
    ColdReadPool& operator=(const ColdReadPool&) = delete;

    void run(size_t n, const std::function<void(size_t)>& fn) {
        if (n == 0) return;
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(m_);
            fn_ = &fn;
            n_ = n;
            next_ = 0;
            pending_ = n;
            error_ = nullptr;
            cv_.notify_all();
            done_cv_.wait(lk, [this] { return pending_ == 0; });
            fn_ = nullptr;
            n_ = 0;
            err = std::exchange(error_, nullptr);
        }
        if (err) std::rethrow_exception(err);
    }

private:
    void loop() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [this] { return stop_ || next_ < n_; });
            if (stop_) return;
            const size_t i = next_++;
            const std::function<void(size_t)>* fn = fn_;
            lk.unlock();
            std::exception_ptr err;
            try {
                (*fn)(i);
            } catch (...) {
                err = std::current_exception();
            }
            lk.lock();
            if (err) {
                if (!error_) error_ = err;
                pending_ -= (n_ - next_);  // tasks that will never start
                next_ = n_;
            }
            if (--pending_ == 0) done_cv_.notify_all();
        }
    }

    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(size_t)>* fn_ = nullptr;
    size_t n_ = 0, next_ = 0, pending_ = 0;
    std::exception_ptr error_;
    bool stop_ = false;
};

} // namespace xe2
