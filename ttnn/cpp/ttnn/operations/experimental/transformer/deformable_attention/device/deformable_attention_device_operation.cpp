#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/work_split.hpp>

#include "ttnn/types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

#include "deformable_attention_device_operation.hpp"
#include "deformable_attention_program_factory.hpp"

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

void DeformableAttentionDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& value_tensor = tensor_args.input_tensor;
    const auto& flipped_spatial_shapes = tensor_args.flipped_spatial_shapes;
    const auto& sampling_locations = tensor_args.sampling_locations;
    const auto& attention_weights = tensor_args.attention_weights;
    const auto& bilinear_weight_hash = tensor_args.bilinear_weight_hash;
    const auto& optional_output_tensor = tensor_args.output_tensor;

    auto use_fp32 = args.use_fp32;
    auto use_bilinear_weight_hash = args.use_bilinear_weight_hash;

    // Validate tensor layout
    TT_FATAL(value_tensor.layout() == Layout::ROW_MAJOR, "Only ROW_MAJOR layout is supported for input value!");
    TT_FATAL(flipped_spatial_shapes.layout() == Layout::TILE, "Only TILE layout is supported for spatial_shapes!");
    TT_FATAL(attention_weights.layout() == Layout::TILE, "Only TILE layout is supported for attention_weights!");
    TT_FATAL(sampling_locations.layout() == Layout::TILE, "Only TILE layout is supported for sampling_locations!");

    // Validate dtype
    if (use_fp32) {
        TT_FATAL(
            attention_weights.dtype() == DataType::FLOAT32,
            "Only FLOAT32 is supported for attention_weights when set use_fp32!");
        TT_FATAL(
            sampling_locations.dtype() == DataType::FLOAT32,
            "Only FLOAT32 is supported for sampling_locations when set use_fp32!");
    } else {
        TT_FATAL(
            attention_weights.dtype() == DataType::BFLOAT16,
            "Only BFLOAT16 is supported for attention_weights when not set use_fp32!");
        TT_FATAL(
            sampling_locations.dtype() == DataType::BFLOAT16,
            "Only BFLOAT16 is supported for sampling_locations when not set use_fp32!");
    }

    // Validate memory layout
    TT_FATAL(
        value_tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Only INTERLEAVED is supported for input value!");
    TT_FATAL(
        attention_weights.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Only INTERLEAVED is supported for attention_weights!");
    TT_FATAL(
        sampling_locations.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Only INTERLEAVED is supported for sampling_locations!");

    // Use bilinear weight hash validation
    if (use_bilinear_weight_hash) {
        auto bilinear_weight_hash_ = bilinear_weight_hash.value();
        TT_FATAL(
            bilinear_weight_hash_.layout() == Layout::ROW_MAJOR,
            "Only ROW_MAJOR layout is supported for bilinear_weight_hash!");
        if (use_fp32) {
            TT_FATAL(
                bilinear_weight_hash_.dtype() == DataType::FLOAT32,
                "Only FLOAT32 is supported for bilinear_weight_hash, if use_fp32 = True!");
        } else {
            TT_FATAL(
                bilinear_weight_hash_.dtype() == DataType::BFLOAT16,
                "Only BFLOAT16 is supported for bilinear_weight_hash, if use_fp32 = False!");
        }
    }

    // Validate output tensor shape
    if (optional_output_tensor.has_value()) {
        TT_FATAL(
            optional_output_tensor.value().memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "Only INTERLEAVED memory layout is supported for outputs in deformable attention!");
    }
}

DeformableAttentionResultSpec DeformableAttentionDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto is_padded_input = args.is_padded_input;
    auto batch_size = args.batch_size;
    auto num_queries = args.num_queries;
    auto num_heads = args.num_heads;
    auto output_mem_config = args.output_mem_config;

    const auto& optional_output_tensor = tensor_args.output_tensor;
    if (optional_output_tensor.has_value()) {
        return {optional_output_tensor->tensor_spec()};
    }

    // Input shapes and validate
    const auto& value_tensor = tensor_args.input_tensor;
    auto value_shape = value_tensor.logical_shape();

    // Allocate output tensor
    ttnn::Shape output_shape;
    if (is_padded_input) {
        output_shape = ttnn::Shape({
            batch_size,
            num_queries,
            num_heads,
            value_shape[3],
        });
    } else {
        output_shape = ttnn::Shape({
            batch_size,
            num_queries,
            num_heads * value_shape[3],
        });
    }

    return {TensorSpec(
        output_shape, TensorLayout(value_tensor.dtype(), PageConfig(value_tensor.layout()), output_mem_config))};
}

DeformableAttentionResult DeformableAttentionDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // already preallocate
    const auto& optional_output_tensor = tensor_args.output_tensor;
    if (optional_output_tensor.has_value()) {
        return {optional_output_tensor.value()};
    }

    auto specs = compute_output_specs(args, tensor_args);

    return {create_device_tensor(std::get<0>(specs), tensor_args.input_tensor.device())};
}

ttsl::hash::hash_t DeformableAttentionDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& flipped_spatial_shapes = tensor_args.flipped_spatial_shapes;
    const auto& sampling_locations = tensor_args.sampling_locations;
    const auto& attention_weights = tensor_args.attention_weights;

    operation::Hash hash = operation::hash_operation<DeformableAttentionDeviceOperation>(
        args.use_fp32,
        args.use_bilinear_weight_hash,
        args.is_padded_input,
        args.is_denormed_grid,
        args.batch_size,
        args.num_keys,
        args.num_heads,
        args.num_queries,
        args.num_levels,
        args.num_points,
        args.output_mem_config,
        args.compute_kernel_config,
        input_tensor,
        flipped_spatial_shapes,
        sampling_locations,
        attention_weights,
        input_tensor.device()->compute_with_storage_grid_size());

    return hash;
}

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
    const std::optional<Tensor>& output_tensor) {
    using OperationType = ttnn::experimental::prim::DeformableAttentionDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        .use_fp32 = use_fp32,
        .use_bilinear_weight_hash = use_bilinear_weight_hash,
        .is_padded_input = is_padded_input,
        .is_denormed_grid = is_denormed_grid,
        .batch_size = batch_size,
        .num_keys = num_keys,
        .num_heads = num_heads,
        .num_queries = num_queries,
        .num_levels = num_levels,
        .num_points = num_points,
        .output_mem_config = output_mem_config,
        .compute_kernel_config = compute_kernel_config,
    };

    auto tensor_args = OperationType::tensor_args_t{
        .input_tensor = input_tensor,
        .flipped_spatial_shapes = flipped_spatial_shapes,
        .sampling_locations = sampling_locations,
        .attention_weights = attention_weights,
        .bilinear_weight_hash = bilinear_weight_hash,
        .output_tensor = output_tensor,
    };

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
