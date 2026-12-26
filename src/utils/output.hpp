#pragma once

#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

class AsyncOutput
{
public:

    AsyncOutput() = default;
    AsyncOutput(const AsyncOutput&) = delete;
    AsyncOutput& operator=(const AsyncOutput&) = delete;
    AsyncOutput(AsyncOutput&&) = delete;
    AsyncOutput& operator=(AsyncOutput&&) = delete;

    ~AsyncOutput()
    {
        {
            std::lock_guard lock(m_mutex);
            m_stopping = true;
        }
        m_cv.notify_all();
        if (m_worker.joinable()) m_worker.join();
    }

    // Start the persistent writer thread
    void start()
    {
        std::lock_guard lock(m_mutex);
        if (!m_worker.joinable() && !m_stopping) m_worker = std::thread(&AsyncOutput::worker_loop, this);
    }

    // Queue a complete formatted message without blocking the caller
    void push(std::string msg)
    {
        {
            std::lock_guard lock(m_mutex);
            if (!m_worker.joinable() && !m_stopping) m_worker = std::thread(&AsyncOutput::worker_loop, this);
            m_queue.push_back(std::move(msg));
        }
        m_cv.notify_one();
    }

    // Block until all previously queued messages have been written and flushed
    void flush()
    {
        std::unique_lock lock(m_mutex);
        if (!m_worker.joinable()) return;
        m_done_cv.wait(lock, [this] { return m_queue.empty() && !m_writing; });
    }

    // Write a short synchronous line without interleaving with the writer thread
    void write_sync(std::string_view msg)
    {
        std::lock_guard io_lock(m_io_mutex);
        std::fwrite(msg.data(), 1, msg.size(), stdout);
        std::fflush(stdout);
    }

private:

    void worker_loop()
    {
        std::vector<std::string> batch;
        std::string coalesced;
        coalesced.reserve(1024);

        while (true)
        {
            {
                std::unique_lock lock(m_mutex);
                m_cv.wait(lock, [this] { return !m_queue.empty() || m_stopping; });
                if (m_queue.empty() && m_stopping) break;

                batch.swap(m_queue);
                m_writing = true;
            }

            if (batch.size() == 1)
            {
                const std::string& msg = batch[0];
                std::lock_guard io_lock(m_io_mutex);
                std::fwrite(msg.data(), 1, msg.size(), stdout);
                std::fflush(stdout);
            }
            else
            {
                coalesced.clear();
                for (const std::string& msg : batch) coalesced.append(msg);
                std::lock_guard io_lock(m_io_mutex);
                std::fwrite(coalesced.data(), 1, coalesced.size(), stdout);
                std::fflush(stdout);
            }
            batch.clear();

            {
                std::lock_guard lock(m_mutex);
                m_writing = false;
                if (m_queue.empty()) m_done_cv.notify_all();
            }
        }
    }

    std::mutex m_mutex;
    std::mutex m_io_mutex;
    std::condition_variable m_cv;
    std::condition_variable m_done_cv;
    std::vector<std::string> m_queue;
    std::thread m_worker;
    bool m_writing = false;
    bool m_stopping = false;
};
