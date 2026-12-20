// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

#include <poll.h>
#include <sys/socket.h>

namespace xe2 {

// One timer per active SSE stream, bounded by the HTTP worker pool. It keeps
// running while the request waits for a slot or the backend has no callbacks.
class HttpSseHeartbeat {
    using Clock = std::chrono::steady_clock;
    const int fd_;
    const std::chrono::milliseconds interval_;
    const std::string frame_;
    Clock::time_point deadline_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stopped_ = false;
    std::thread timer_;

    void run() {
        std::unique_lock lock(mu_);
        while (!stopped_) {
            const auto deadline = deadline_;
            if (cv_.wait_until(lock, deadline, [&] { return stopped_; })) return;
            // Data frames only push the deadline back. Check at the old deadline
            // instead of waking the timer for every generated token.
            if (Clock::now() < deadline_) continue;

            const auto size = frame_.size();
            const auto sent = ::send(fd_, frame_.data(), size, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (sent == static_cast<ssize_t>(size)) {
                deadline_ = Clock::now() + interval_;
            } else if (sent > 0) {
                // Drain the remaining bytes of the tiny keep-alive frame with a short poll budget so a
                // momentary socket buffer fill on congested WiFi never tears down a healthy SSE stream.
                size_t off = static_cast<size_t>(sent);
                const auto finish_by = Clock::now() + std::chrono::seconds(2);
                bool ok = true;
                while (off < size && !stopped_) {
                    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(finish_by - Clock::now()).count();
                    if (rem_ms <= 0) { ok = false; break; }
                    pollfd pfd{fd_, POLLOUT, 0};
                    const int pr = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(rem_ms, 200)));
                    if (pr < 0) {
                        if (errno == EINTR) continue;
                        ok = false;
                        break;
                    }
                    if (pr == 0) continue;
                    const auto more = ::send(fd_, frame_.data() + off, size - off, MSG_NOSIGNAL | MSG_DONTWAIT);
                    if (more > 0) {
                        off += static_cast<size_t>(more);
                    } else if (more < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                        continue;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if (ok && off == size) {
                    deadline_ = Clock::now() + interval_;
                } else {
                    ::shutdown(fd_, SHUT_RDWR);
                    return;
                }
            } else if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                // Backpressure on the socket must not stall the timer or the HTTP worker.
                deadline_ = Clock::now() + std::min(interval_, std::chrono::milliseconds(250));
            } else {
                ::shutdown(fd_, SHUT_RDWR);
                return;
            }
        }
    }

public:
    HttpSseHeartbeat(int fd, std::chrono::milliseconds interval, std::string frame = ": keep-alive\n\n")
        : fd_(fd), interval_(interval), frame_(std::move(frame)), deadline_(Clock::now() + interval) {
        if (interval_.count() > 0) timer_ = std::thread([this] { run(); });
    }
    HttpSseHeartbeat(const HttpSseHeartbeat&) = delete;
    HttpSseHeartbeat& operator=(const HttpSseHeartbeat&) = delete;
    ~HttpSseHeartbeat() { stop(); }

    template <class Write>
    bool write(const Write& write_frame) {
        if (!timer_.joinable()) return write_frame();
        std::lock_guard lock(mu_);
        // Hold the lock for the entire frame so comments cannot split a data event.
        if (!write_frame()) return false;
        deadline_ = Clock::now() + interval_;
        return true;
    }

    void stop() {
        if (!timer_.joinable()) return;
        {
            std::lock_guard lock(mu_);
            stopped_ = true;
        }
        cv_.notify_one();
        timer_.join();
    }
};

} // namespace xe2
