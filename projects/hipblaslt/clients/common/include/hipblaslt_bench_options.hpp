/*******************************************************************************
 *
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/
#pragma once

#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Process-wide hipblaslt-bench settings for solution sweeps. Header-only here, because this
// release has no hipblaslt_bench_options.cpp in its client build.
//
// skip_solution_index_str holds --skip_solution_index: solution indices and inclusive ranges
// separated by commas, such as "56046-56068,55825". parse_solution_index_list turns it into the
// ranges in skip_solution_index (and throws std::invalid_argument on a malformed list), and the
// matmul test leaves every solution for which is_skipped_solution is true out of its solution
// list, so a sweep can step over solutions that fault on the problem. solution_start removes
// positions 1 to N-1 of that list and keeps position 0, the heuristic's top solution, as the
// reference and the --skip_slow_solution_ratio baseline, so a sweep that stopped at position N can
// be resumed there. print_solution_list prints the final list as position:index pairs.
//
// skip_faulting_solutions runs the search in child hipblaslt-bench processes, since a solution
// that faults ends the process that ran it. Each child takes its skip list, solution_start, and
// search_keep_index from the search_*_env variables and writes its progress, one record per line,
// to the file in search_progress_env: "list" and the solution indices left after the skip list,
// "start" and the index of each solution before it is prepared, "result", the index and mean
// microseconds of each solution measured, and "end" once its search is done. A child that stops
// after a "start" without an "end" ended on that solution, which the next child skips, resuming
// at next_solution_start. search_keep_index names the fastest solution measured so far; the child
// keeps it after position 0 even when solution_start removes it, so the last child, whose search
// completes, picks the winner among every solution that ran. search_test_fault_env names a
// solution at which a child aborts, for testing.
namespace hipblaslt_bench_options
{
    inline std::string& skip_solution_index_str()
    {
        static std::string v;
        return v;
    }

    inline std::vector<std::pair<int32_t, int32_t>> parse_solution_index_list(std::string const& list)
    {
        std::vector<std::pair<int32_t, int32_t>> ranges;
        if(list.empty())
            return ranges;
        auto invalid = [&list]() {
            return std::invalid_argument("Invalid solution index list \"" + list
                                         + "\": expected indices or ranges such as 12,40-45");
        };
        auto number = [&invalid](std::string const& s) {
            if(s.empty() || s.size() > 10
               || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); }))
                throw invalid();
            const long long v = std::stoll(s);
            if(v > std::numeric_limits<int32_t>::max())
                throw invalid();
            return static_cast<int32_t>(v);
        };
        for(size_t pos = 0;;)
        {
            const size_t      end  = list.find(',', pos);
            const std::string item = list.substr(pos, end == std::string::npos ? end : end - pos);
            const size_t      dash = item.find('-');
            const int32_t     lo   = number(item.substr(0, dash));
            const int32_t     hi   = dash == std::string::npos ? lo : number(item.substr(dash + 1));
            if(hi < lo)
                throw invalid();
            ranges.emplace_back(lo, hi);
            if(end == std::string::npos)
                return ranges;
            pos = end + 1;
        }
    }

    inline std::vector<std::pair<int32_t, int32_t>>& skip_solution_index()
    {
        static std::vector<std::pair<int32_t, int32_t>> v;
        return v;
    }

    inline bool is_skipped_solution(int32_t index)
    {
        for(auto const& range : skip_solution_index())
            if(index >= range.first && index <= range.second)
                return true;
        return false;
    }

    inline int32_t& solution_start()
    {
        static int32_t v = 0;
        return v;
    }

    inline bool& print_solution_list()
    {
        static bool v = false;
        return v;
    }

    inline constexpr char search_progress_env[]   = "HIPBLASLT_BENCH_SEARCH_PROGRESS";
    inline constexpr char search_skip_env[]       = "HIPBLASLT_BENCH_SEARCH_SKIP";
    inline constexpr char search_start_env[]      = "HIPBLASLT_BENCH_SEARCH_START";
    inline constexpr char search_keep_env[]       = "HIPBLASLT_BENCH_SEARCH_KEEP";
    inline constexpr char search_test_fault_env[] = "HIPBLASLT_BENCH_SEARCH_TEST_FAULT";

    struct SearchProgress
    {
        std::vector<int32_t>                    list;
        int32_t                                 started  = -1;
        bool                                    finished = false;
        std::vector<std::pair<int32_t, double>> results;
    };

    inline bool& skip_faulting_solutions()
    {
        static bool v = false;
        return v;
    }

    inline int32_t& search_keep_index()
    {
        static int32_t v = -1;
        return v;
    }

    inline const char* search_progress_path()
    {
        const char* path = std::getenv(search_progress_env);
        return path && *path ? path : nullptr;
    }

    inline void apply_search_child_environment()
    {
        if(!search_progress_path())
            return;
        if(const char* skip = std::getenv(search_skip_env))
            skip_solution_index_str() = skip;
        if(const char* start = std::getenv(search_start_env))
            solution_start() = std::stoi(start);
        if(const char* keep = std::getenv(search_keep_env))
            search_keep_index() = std::stoi(keep);
    }

    // Each record is written and closed before the child goes on, so it survives a fault.
    inline void record_search_progress(std::string const& line)
    {
        if(const char* path = search_progress_path())
            std::ofstream(path, std::ios::app) << line << '\n';
    }

    inline void record_search_list(std::vector<int32_t> const& indices)
    {
        if(!search_progress_path())
            return;
        std::string line = "list";
        for(int32_t index : indices)
            line += " " + std::to_string(index);
        record_search_progress(line);
    }

    inline void record_search_start(int32_t index)
    {
        if(!search_progress_path())
            return;
        record_search_progress("start " + std::to_string(index));
        const char* fault = std::getenv(search_test_fault_env);
        // abort is poisoned in hipblaslt-test (utility.hpp), which includes this header after it.
        if(fault && *fault && std::stoi(fault) == index)
            std::raise(SIGABRT);
    }

    inline void record_search_result(int32_t index, double time_us)
    {
        if(search_progress_path())
            record_search_progress("result " + std::to_string(index) + " "
                                   + std::to_string(time_us));
    }

    inline void record_search_end()
    {
        if(search_progress_path())
            record_search_progress("end");
    }

    inline SearchProgress parse_search_progress(std::string const& text)
    {
        SearchProgress progress;
        // A line without its newline was cut short by the fault and is ignored.
        for(size_t pos = 0, end; (end = text.find('\n', pos)) != std::string::npos; pos = end + 1)
        {
            std::istringstream line(text.substr(pos, end - pos));
            std::string        record;
            line >> record;
            int32_t index;
            double  time_us;
            if(record == "list")
            {
                progress.list.clear();
                while(line >> index)
                    progress.list.push_back(index);
            }
            else if(record == "start" && line >> index)
            {
                progress.started  = index;
                progress.finished = false;
            }
            else if(record == "result" && line >> index >> time_us)
                progress.results.emplace_back(index, time_us);
            else if(record == "end")
                progress.finished = true;
        }
        return progress;
    }

    inline int32_t
        next_solution_start(std::vector<int32_t> const& list, int32_t start, int32_t faulted)
    {
        const auto found = std::find(list.begin(), list.end(), faulted);
        if(found == list.end())
            throw std::invalid_argument("Solution " + std::to_string(faulted)
                                        + " is not in the solution list");
        // Skipping the faulted solution moves the ones after it up a position.
        const int32_t position = static_cast<int32_t>(found - list.begin());
        if(position >= std::max(start, 1))
            return position;
        // Position 0 or the kept solution faulted, before any solution from start ran.
        return start > 1 ? start - 1 : 0;
    }
}
