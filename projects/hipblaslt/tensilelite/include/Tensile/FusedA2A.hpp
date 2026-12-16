// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>

namespace TensileLite
{
    enum class FusedA2A : int
    {
        Disabled = 0,
        GemmA2A,
        A2AGemm,
        GemmRS,
        GemmAR,
        GemmAG,
        GemmBcast,
        Count
    };

    inline std::string ToString(FusedA2A mode)
    {
        switch(mode)
        {
        case FusedA2A::Disabled:
            return "Disabled";
        case FusedA2A::GemmA2A:
            return "GemmA2A";
        case FusedA2A::A2AGemm:
            return "A2AGemm";
        case FusedA2A::GemmRS:
            return "GemmRS";
        case FusedA2A::GemmAR:
            return "GemmAR";
        case FusedA2A::GemmAG:
            return "GemmAG";
        case FusedA2A::GemmBcast:
            return "GemmBcast";
        default:
            return "Invalid";
        }
    }

    // GemmRS, GemmAR, GemmAG and GemmBcast share GemmRS's band tiling, work-group order, counters
    // and SDMA band pushes. GemmAR is GemmRS followed by an all-gather of the reduced segments into
    // every rank's receive buffer; GemmAG is a plain GEMM of each rank's N columns all-gathered the
    // same way; GemmBcast copies rank 0's D into every rank's receive buffer.
    inline bool isFusedRSFamily(FusedA2A mode)
    {
        return mode == FusedA2A::GemmRS || mode == FusedA2A::GemmAR || mode == FusedA2A::GemmAG
               || mode == FusedA2A::GemmBcast;
    }

    // The modes whose kernels reduce-scatter (receive and add the peers' partials).
    inline bool isFusedRSReduce(FusedA2A mode)
    {
        return mode == FusedA2A::GemmRS || mode == FusedA2A::GemmAR;
    }

    inline std::ostream& operator<<(std::ostream& stream, FusedA2A mode)
    {
        return stream << ToString(mode);
    }

    inline std::istream& operator>>(std::istream& stream, FusedA2A& mode)
    {
        std::string name;
        stream >> name;
        for(int i = 0; i < static_cast<int>(FusedA2A::Count); i++)
            if(ToString(static_cast<FusedA2A>(i)) == name)
            {
                mode = static_cast<FusedA2A>(i);
                return stream;
            }
        throw std::invalid_argument("FusedA2A '" + name
                                    + "' is not one of Disabled, GemmA2A, A2AGemm, GemmRS, GemmAR, GemmAG, GemmBcast");
    }
} // namespace TensileLite
