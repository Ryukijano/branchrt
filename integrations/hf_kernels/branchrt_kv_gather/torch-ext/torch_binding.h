#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <string>
#include <vector>

namespace branchrt_hf {

// Return the compiled CUDA kernel version string.
std::string kv_k1_version();

// Validate slot/time index arrays on device without implicit allocations.
int64_t kv_k1_validate_indices(
    const torch::Tensor& src_slot,
    const torch::Tensor& dst_slot,
    const c10::optional<torch::Tensor>& src_t,
    const c10::optional<torch::Tensor>& dst_t,
    int64_t n_src_slots,
    int64_t n_dst_slots,
    int64_t t_src,
    int64_t t_dst,
    bool check_alias,
    torch::Tensor& err_out);

// Canonical 6D strided gather/scatter: [L, N_slots, H_kv, T, S, D].
int64_t kv_slot_gather_scatter_6d(
    const torch::Tensor& src,
    torch::Tensor& dst,
    const c10::optional<torch::Tensor>& src_scales,
    const c10::optional<torch::Tensor>& dst_scales,
    const torch::Tensor& src_slot,
    const torch::Tensor& dst_slot,
    const c10::optional<torch::Tensor>& src_t,
    const c10::optional<torch::Tensor>& dst_t,
    int64_t mode,
    int64_t group_size,
    bool strict_finite,
    const c10::optional<torch::Tensor>& err_out);

// Multi-layer pointer-table gather/scatter over L independent 5D layer buffers.
int64_t kv_slot_gather_scatter_ptrs(
    const torch::Tensor& src_ptrs,
    const torch::Tensor& dst_ptrs,
    const c10::optional<torch::Tensor>& src_scale_ptrs,
    const c10::optional<torch::Tensor>& dst_scale_ptrs,
    const torch::Tensor& src_slot,
    const torch::Tensor& dst_slot,
    const c10::optional<torch::Tensor>& src_t,
    const c10::optional<torch::Tensor>& dst_t,
    int64_t mode,
    int64_t data_dtype,
    int64_t L,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t D,
    int64_t group_size,
    const std::vector<int64_t>& src_strides,
    const std::vector<int64_t>& dst_strides,
    const std::vector<int64_t>& scale_strides,
    bool strict_finite,
    const c10::optional<torch::Tensor>& err_out);

}  // namespace branchrt_hf
