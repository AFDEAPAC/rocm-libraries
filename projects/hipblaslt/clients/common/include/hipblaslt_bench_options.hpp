/*******************************************************************************
 *
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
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
}
