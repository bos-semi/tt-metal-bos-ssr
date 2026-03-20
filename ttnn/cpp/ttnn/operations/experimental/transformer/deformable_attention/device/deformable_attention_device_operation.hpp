#pragma once
#include <optional>

#include <tt-metalium/constants.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"

#include "deformable_attention_program_factory.hpp"
#include "deformable_attention_device_operation_types.hpp"

namespace ttnn::experimental::prim {

struct DeformableAttentionDeviceOperation {
    using operation_attributes_t = DeformableAttentionParams;
    using tensor_args_t = DeformableAttentionInputs;
    using spec_return_value_t = DeformableAttentionResultSpec;
    using tensor_return_value_t = DeformableAttentionResult;
    using program_factory_t = std::variant<DeformableAttentionProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t& args, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {
ttnn::experimental::prim::DeformableAttentionResult deformable_attention(
    const Tensor& input_tensor,
    const Tensor& flipped_spatial_shapes,
    const Tensor& sampling_locations,
    const Tensor& attention_weights,
    const bool use_fp32,
    const bool use_bilinear_weight_hash,
    const bool is_padded_input,
    const bool is_denormed_grid,
    const uint32_t batch_size,
    const uint32_t num_keys,
    const uint32_t num_heads,
    const uint32_t num_queries,
    const uint32_t num_levels,
    const uint32_t num_points,
    const MemoryConfig output_mem_config,
    const DeviceComputeKernelConfig compute_kernel_config,
    const std::optional<Tensor>& bilinear_weight_hash,
    const std::optional<Tensor>& output_tensor);
}  // namespace ttnn::prim
