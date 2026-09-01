/*
 * ghex-org
 *
 * Copyright (c) 2014-2026, ETH Zurich
 * All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once

#include <gtest/gtest.h>
#include <mpi.h>
#include <stdexcept>
#include <string>

#include <ghex/context.hpp>

namespace ghex::test
{
inline bool
is_nccl_backend()
{
    static const bool result =
        ghex::context(MPI_COMM_WORLD, false).transport_context()->get_transport_option("name") ==
        std::string("nccl");
    return result;
}

inline bool
is_rccl_backend()
{
    static const bool result =
        ghex::context(MPI_COMM_WORLD, false).transport_context()->get_transport_option("name") ==
        std::string("rccl");
    return result;
}

// NCCL-like backends (NCCL and RCCL) share the same semantics and
// restrictions: ordered communication, no cancellation, no thread_safe
// option, and self-send/recv only within groups.
inline bool
is_nccl_like_backend()
{
    return is_nccl_backend() || is_rccl_backend();
}

inline void
handle_nccl_like_thread_safe_exception(std::runtime_error const& e)
{
    if (is_nccl_backend()) { EXPECT_STREQ(e.what(), "NCCL not supported with thread_safe = true"); }
    else if (is_rccl_backend())
    {
        EXPECT_STREQ(e.what(), "RCCL not supported with thread_safe = true");
    }
    else { throw; }
}

inline void
handle_nccl_like_self_comm_exception(std::runtime_error const& e)
{
    if (is_nccl_backend())
    {
        EXPECT_STREQ(e.what(), "oomph NCCL backend: self-send/recv requires an active NCCL group. "
                               "Use start_group()/end_group() around self-send/recv operations.");
    }
    else if (is_rccl_backend())
    {
        EXPECT_STREQ(e.what(), "oomph RCCL backend: self-send/recv requires an active RCCL group. "
                               "Use start_group()/end_group() around self-send/recv operations.");
    }
    else { throw; }
}
} // namespace ghex::test
