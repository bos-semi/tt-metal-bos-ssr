#pragma once

#include "ttnn/operations/data_movement/bcast/bcast.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/decorators.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::experimental {
Tensor deformable_attention(
    const Tensor& input,
    const Tensor& spatial_shapes,
    const Tensor& sampling_locations,
    const Tensor& attention_weights,
    const bool use_fp32,
    const bool is_denormed_grid,
    const std::optional<Tensor> bilinear_weight_hash = std::nullopt,  // [steps, steps, 4]
    const std::optional<const MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);
}  // namespace ttnn::experimental
