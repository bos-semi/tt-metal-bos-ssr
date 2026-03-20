// SPDX-FileCopyrightText: © 2024 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::transformer::detail {
namespace nb = nanobind;
void bind_deformable_attention(nb::module_& module);
}  // namespace ttnn::operations::experimental::transformer::detail
