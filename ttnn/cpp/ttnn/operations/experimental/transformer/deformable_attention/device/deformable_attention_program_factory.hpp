// SPDX-FileCopyrightText: © 2024 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "deformable_attention_device_operation_types.hpp"

#include <tt-metalium/host_api.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/core.hpp"

namespace ttnn::experimental::prim {

using namespace tt::constants;

struct DeformableAttentionProgramFactory {
    struct shared_variables_t {
        tt::tt_metal::KernelHandle reader_kernel_id;
        tt::tt_metal::KernelHandle compute_kernel_id;
        tt::tt_metal::KernelHandle writer_kernel_id;
        std::vector<CoreCoord> cores;
        CoreRangeSet core_group_1;
        uint32_t num_units_per_core_group_1;
        uint32_t num_units_per_core_group_2;
        bool use_bilinear_weight_hash;
        Buffer* value_buffer;
        Buffer* flipped_shapes_buffer;
        Buffer* grid_buffer;
        Buffer* weights_buffer;
        Buffer* dst_buffer;
    };

    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const DeformableAttentionParams& operation_attributes,
        const DeformableAttentionInputs& tensor_args,
        DeformableAttentionResult& output);

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const DeformableAttentionParams& operation_attributes,
        const DeformableAttentionInputs& tensor_args,
        DeformableAttentionResult& output);

    static cached_program_t deformable_attention_multi_core_interleaved(
        const DeformableAttentionParams& operation_attributes,
        const DeformableAttentionInputs& tensor_args,
        DeformableAttentionResult& output);
};

}  // namespace ttnn::experimental::prim
