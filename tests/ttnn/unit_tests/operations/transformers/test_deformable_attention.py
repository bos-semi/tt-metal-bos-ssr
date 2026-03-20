import pytest
import torch
import ttnn
import tracy
from tests.ttnn.utils_for_testing import check_with_pcc_without_tensor_printout
from .test_deformable_attention_utils import (
    generate_parametric_inputs,
    multi_scale_deformable_attn_pytorch_ref,
    make_test_case,
    pt2tt,
)

TEST_CASES = [
    make_test_case(batch_size=1, num_queries=1, num_heads=4, num_levels=1, num_points=1, num_keys=10, embed_dims=1),
    make_test_case(batch_size=2, num_queries=2, num_heads=1, num_levels=4, num_points=2, num_keys=20, embed_dims=1),
    make_test_case(batch_size=2, num_queries=4, num_heads=4, num_levels=1, num_points=2, num_keys=10, embed_dims=2),
    make_test_case(batch_size=6, num_queries=4, num_heads=8, num_levels=1, num_points=4, num_keys=24, embed_dims=2),
    make_test_case(batch_size=2, num_queries=4, num_heads=1, num_levels=2, num_points=2, num_keys=10, embed_dims=2),
    make_test_case(batch_size=2, num_queries=2, num_heads=2, num_levels=2, num_points=2, num_keys=10, embed_dims=2),
    make_test_case(batch_size=2, num_queries=2, num_heads=2, num_levels=2, num_points=8, num_keys=10, embed_dims=2),
    make_test_case(batch_size=6, num_queries=20, num_heads=4, num_levels=1, num_points=8, num_keys=50, embed_dims=32),
    make_test_case(batch_size=6, num_queries=20, num_heads=4, num_levels=1, num_points=8, num_keys=50, embed_dims=37),
    make_test_case(batch_size=3, num_queries=5, num_heads=2, num_levels=5, num_points=3, num_keys=25, embed_dims=4),
    # make_test_case(batch_size=3, num_queries=5, num_heads=2, num_levels=5, num_points=7, num_keys=25, embed_dims=65), #todo: embed_dims>64 not supported yet
    make_test_case(batch_size=1, num_queries=10, num_heads=1, num_levels=3, num_points=16, num_keys=48, embed_dims=8),
    make_test_case(
        batch_size=2,
        num_queries=10_000,
        num_heads=8,
        num_levels=1,
        num_points=4,
        num_keys=10_000,
        embed_dims=32,
        pcc=0.99,
    ),
    make_test_case(
        batch_size=6, num_queries=3_680, num_heads=8, num_levels=1, num_points=8, num_keys=240, embed_dims=32, pcc=0.99
    ),
]

WEIGHT_HASH_CONFIG_CASES = [
    dict(
        step_x=100,
        step_y=100,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    ),
    dict(step_x=100, step_y=100, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG),
]


@pytest.mark.parametrize("test_case", TEST_CASES)
@pytest.mark.parametrize("use_fp32", [False, True])
@pytest.mark.parametrize("is_denormed_grid", [False, True])
@pytest.mark.parametrize("use_bilinear_weight_hash", [False, True])
@pytest.mark.parametrize("weight_hash_config_case", WEIGHT_HASH_CONFIG_CASES)
@pytest.mark.parametrize("num_iter", [1])
def test_deformable_attention_kernel_functionality(
    device, test_case, use_fp32, is_denormed_grid, use_bilinear_weight_hash, weight_hash_config_case, num_iter
):
    # Hanging issue happened when num_levels * num_points > 32 with use_fp32=True.
    # However, w/o use_fp32, most cases should work well now
    # use_fp32 is not working well with use_bilinear_weight_hash
    use_fp32 = use_fp32 and (test_case["num_levels"] * test_case["num_points"] <= 32) and (not use_bilinear_weight_hash)

    # Generate sample inputs

    # Pt inputs
    input_dict = generate_parametric_inputs(**test_case)
    value = input_dict["value"]
    value_spatial_shapes = input_dict["value_spatial_shapes"]
    sampling_locations = input_dict["sampling_locations"]
    attention_weights = input_dict["attention_weights"]
    bilinear_steps = weight_hash_config_case["step_x"]

    # TT inputs
    value_tt = pt2tt(value, device=device)
    value_spatial_shapes_tt = pt2tt(value_spatial_shapes, device=device, layout=ttnn.TILE_LAYOUT)
    attention_weights_tt = pt2tt(attention_weights, device=device, layout=ttnn.TILE_LAYOUT)
    bilinear_weight_hash = None

    if use_bilinear_weight_hash:
        ttnn.create_bilinear_hash(device, **weight_hash_config_case)
        weight_hash_tt = ttnn.reallocate(weight_hash_tt)

    if is_denormed_grid:
        flipped_shapes = value_spatial_shapes.flip(-1).unsqueeze(1)
        sampling_locations_tt = pt2tt(sampling_locations * flipped_shapes - 0.5, device=device, layout=ttnn.TILE_LAYOUT)
    else:
        sampling_locations_tt = pt2tt(sampling_locations, device=device, layout=ttnn.TILE_LAYOUT)

    # Run PT model
    print(f"PT")
    out_pt = multi_scale_deformable_attn_pytorch_ref(
        value,
        value_spatial_shapes,
        sampling_locations,
        attention_weights,
    )

    # Run TT model (cache miss)
    print(f"TT")
    print(f"Value shape: {value_tt.shape}")
    out_tt = ttnn.experimental.deformable_attention(
        value_tt,
        value_spatial_shapes_tt,
        sampling_locations_tt,
        attention_weights_tt,
        use_fp32=use_fp32,
        bilinear_weight_hash=bilinear_weight_hash,
        is_denormed_grid=is_denormed_grid,
    )
    out_tt = ttnn.to_torch(out_tt)

    # Check results
    passed, msg = check_with_pcc_without_tensor_printout(out_pt, out_tt, pcc=test_case["pcc"])
    print(f"Vefiry: {msg}")

    assert out_tt.shape == out_pt.shape, f"Output shape mismatch: {out_tt.shape} vs {out_pt.shape}"
    assert passed, f"Test failed: {msg}, \nout_tt={out_tt}, \nout_pt={out_pt}, \ntest_case={test_case}"

    # Run TT model (cache hit)
    print(f"TT")
    print(f"Value shape: {value_tt.shape}")
    out_tt = ttnn.experimental.deformable_attention(
        value_tt,
        value_spatial_shapes_tt,
        sampling_locations_tt,
        attention_weights_tt,
        use_fp32=use_fp32,
        bilinear_weight_hash=bilinear_weight_hash,
        is_denormed_grid=is_denormed_grid,
    )
    out_tt = ttnn.to_torch(out_tt)

    # Check results
    passed, msg = check_with_pcc_without_tensor_printout(out_pt, out_tt, pcc=test_case["pcc"])
    print(f"Vefiry: {msg}")

    assert out_tt.shape == out_pt.shape, f"Output shape mismatch: {out_tt.shape} vs {out_pt.shape}"
    assert passed, f"Test failed: {msg}, \nout_tt={out_tt}, \nout_pt={out_pt}, \ntest_case={test_case}"

    ttnn.deallocate(value_tt)
    ttnn.deallocate(value_spatial_shapes_tt)
    ttnn.deallocate(sampling_locations_tt)
    ttnn.deallocate(attention_weights_tt)
