#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <utility>

#include "ttnn-nanobind/decorators.hpp"
#include <tt-metalium/core_coord.hpp>
// #include "cpp/nanobind/json_class.hpp"
#include "ttnn/types.hpp"
#include "deformable_attention.hpp"
#include "deformable_attention_nanobind.hpp"

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::operations::experimental::transformer::detail {
void bind_deformable_attention(nb::module_& module) {
    ttnn::bind_function<"deformable_attention", "ttnn.experimental.">(
        module,
        R"doc(
            Multiscale Deformable Attention

            Implements the multiscale deformable attention mechanism, efficiently aggregating information from multiple spatial locations across different feature levels.

            Args:
                value (Tensor): The input value tensor containing features to be attended.
                value_spatial_shapes (Tensor): Tensor describing the spatial shapes of each feature level.
                sampling_locations (Tensor): Tensor specifying the sampling locations for attention.
                attention_weights (Tensor): Weights for each sampling location.
                use_fp32 (bool, optional): If True, attention_weights and sampling_locations are typecast to fp32 before computation to preserve high PCC. The output dtype will still follow the input value dtype.
                memory_config (MemoryConfig, optional): Specifies the memory configuration for the output tensor.
                compute_kernel_config (ComputeKernelConfig, optional): Configuration for the compute kernel. When use_fp32=True, set kernel to HiFi4. fp32_dest_accum is always set to True for this operation.

            Returns:
                Tensor: Output tensor after applying multiscale deformable attention.

            Example:
                out_tt = ttnn.deformable_attention(
                    value_tt,
                    value_spatial_shapes_tt,
                    sampling_locations_tt,
                    attention_weights_tt,
                    use_fp32=True
                )

            Notes:
                - When use_fp32=True, only attention_weights and sampling_locations are cast to fp32. The output tensor's dtype matches the input value tensor.
                - For best accuracy (high PCC), enable use_fp32 and ensure compute_kernel_config uses HiFi4 with fp32_dest_accum=True.
                - memory_config and compute_kernel_config allow fine-tuning of performance and precision for deployment scenarios.
            )doc",
        &ttnn::experimental::deformable_attention,
        nb::arg("input"),
        nb::arg("spatial_shapes"),
        nb::arg("sampling_locations"),
        nb::arg("attention_weights"),
        nb::kw_only(),
        nb::arg("use_fp32") = false,
        nb::arg("is_denormed_grid") = false,
        nb::arg("bilinear_weight_hash") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());
}
}  // namespace ttnn::operations::experimental::transformer::detail
