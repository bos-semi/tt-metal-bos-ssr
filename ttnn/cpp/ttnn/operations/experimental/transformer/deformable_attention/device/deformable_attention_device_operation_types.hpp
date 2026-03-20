// SPDX-FileCopyrightText: © 2024 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn/tensor/memory_config/memory_config.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::experimental::prim {

struct DeformableAttentionParams {
    const bool use_fp32;
    const bool use_bilinear_weight_hash;
    const bool is_padded_input;
    const bool is_denormed_grid;
    const uint32_t batch_size;
    const uint32_t num_keys;
    const uint32_t num_heads;
    const uint32_t num_queries;
    const uint32_t num_levels;
    const uint32_t num_points;
    const MemoryConfig output_mem_config;
    const DeviceComputeKernelConfig compute_kernel_config;
};

struct DeformableAttentionInputs {
    const Tensor input_tensor;
    const Tensor flipped_spatial_shapes;
    const Tensor sampling_locations;
    const Tensor attention_weights;
    const std::optional<Tensor> bilinear_weight_hash;
    const std::optional<Tensor> output_tensor;
};

using DeformableAttentionResultSpec = std::tuple<TensorSpec>;
using DeformableAttentionResult = std::tuple<Tensor>;

}  // namespace ttnn::experimental::prim
