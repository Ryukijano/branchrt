#include "torch_binding.h"

#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "registration.h"

// External C ABI implemented in csrc/kv_gather_scatter.cu.
extern "C" {
const char* kv_k1_version(void);

int kv_k1_validate_indices(
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int idx_dtype,
    int64_t n_ops,
    int64_t n_src_slots,
    int64_t n_dst_slots,
    int64_t t_src,
    int64_t t_dst,
    int has_t,
    int check_alias,
    int32_t* err_out,
    void* stream_ptr);

int kv_slot_gather_scatter_6d(
    const void* src_base,
    void* dst_base,
    const void* src_scales_base,
    void* dst_scales_base,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int mode,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t D,
    int64_t group_size,
    const int64_t* src_strides,
    const int64_t* dst_strides,
    const int64_t* scale_strides,
    int strict_finite,
    int32_t* err_out,
    void* stream_ptr);

int kv_slot_gather_scatter_ptrs(
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    const void* const* src_scale_ptrs,
    void* const* dst_scale_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int mode,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t D,
    int64_t group_size,
    const int64_t* src_strides,
    const int64_t* dst_strides,
    const int64_t* scale_strides,
    int strict_finite,
    int32_t* err_out,
    void* stream_ptr);
}  // extern "C"

namespace branchrt_hf {
namespace {

constexpr int MODE_IDENTITY = 0;
constexpr int MODE_QUANT_I8_SYM = 1;
constexpr int MODE_DEQUANT_I8_SYM = 2;

constexpr int DTYPE_FP32 = 0;
constexpr int DTYPE_FP16 = 1;
constexpr int DTYPE_BF16 = 2;

constexpr int IDX_I32 = 0;
constexpr int IDX_I64 = 1;

int scalar_to_k1_dtype(c10::ScalarType st) {
  switch (st) {
    case c10::ScalarType::Float:
      return DTYPE_FP32;
    case c10::ScalarType::Half:
      return DTYPE_FP16;
    case c10::ScalarType::BFloat16:
      return DTYPE_BF16;
    default:
      TORCH_CHECK(false, "Unsupported BranchRT K1 float dtype: ", st,
                  " (expected float32, float16, or bfloat16)");
  }
}

int scalar_to_idx_dtype(c10::ScalarType st) {
  if (st == c10::ScalarType::Int) return IDX_I32;
  if (st == c10::ScalarType::Long) return IDX_I64;
  TORCH_CHECK(false, "Unsupported index dtype: ", st, " (expected int32 or int64)");
}

void check_cuda_contiguous(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_err_out(const c10::optional<torch::Tensor>& err_out) {
  if (!err_out.has_value()) return;
  const auto& e = err_out.value();
  check_cuda_contiguous(e, "err_out");
  TORCH_CHECK(e.scalar_type() == c10::ScalarType::Int,
              "err_out must have dtype int32");
  TORCH_CHECK(e.numel() >= 1, "err_out must have at least 1 element");
}

void check_index_pair(
    const torch::Tensor& src_slot,
    const torch::Tensor& dst_slot,
    const c10::optional<torch::Tensor>& src_t,
    const c10::optional<torch::Tensor>& dst_t,
    int& idx_dtype_out,
    int& has_t_out,
    int64_t& n_ops_out) {
  check_cuda_contiguous(src_slot, "src_slot");
  check_cuda_contiguous(dst_slot, "dst_slot");
  TORCH_CHECK(src_slot.dim() == 1 && dst_slot.dim() == 1,
              "src_slot and dst_slot must be 1D tensors");
  TORCH_CHECK(src_slot.numel() == dst_slot.numel(),
              "src_slot and dst_slot must have equal length");
  TORCH_CHECK(src_slot.scalar_type() == dst_slot.scalar_type(),
              "src_slot and dst_slot must share the same dtype (no silent cast)");
  idx_dtype_out = scalar_to_idx_dtype(src_slot.scalar_type());
  n_ops_out = src_slot.numel();

  TORCH_CHECK(src_t.has_value() == dst_t.has_value(),
              "src_t and dst_t must either both be provided or both be None");
  has_t_out = src_t.has_value() ? 1 : 0;
  if (has_t_out) {
    check_cuda_contiguous(src_t.value(), "src_t");
    check_cuda_contiguous(dst_t.value(), "dst_t");
    TORCH_CHECK(src_t.value().dim() == 1 && dst_t.value().dim() == 1,
                "src_t and dst_t must be 1D tensors");
    TORCH_CHECK(src_t.value().numel() == n_ops_out &&
                    dst_t.value().numel() == n_ops_out,
                "src_t and dst_t must match n_ops length");
    TORCH_CHECK(src_t.value().scalar_type() == src_slot.scalar_type() &&
                    dst_t.value().scalar_type() == src_slot.scalar_type(),
                "src_t and dst_t must match slot index dtype");
  }
}

// `kv_gather_scatter.cu` always reads 6 stride entries (`s[0]` is ignored in
// pointer-table mode; `s[1..5]` describe `[N_slots, H_kv, T, S, D]`). Accept
// either 5D layer strides (prepending 0) or 6D strides so callers never risk an
// out-of-bounds read past a 5-element vector.
std::array<int64_t, 6> normalize_strides_6d(
    const std::vector<int64_t>& in, const char* name) {
  TORCH_CHECK(in.size() == 5 || in.size() == 6, name,
              " must have 5 elements (layer strides) or 6 elements");
  std::array<int64_t, 6> out{};
  const size_t offset = (in.size() == 5) ? 1 : 0;
  for (size_t i = 0; i < in.size(); ++i) {
    TORCH_CHECK(in[i] >= 0, name, " entries must be non-negative");
    out[offset + i] = in[i];
  }
  return out;
}

void* current_cuda_stream(const torch::Tensor& ref) {
  auto stream = c10::cuda::getCurrentCUDAStream(ref.device().index());
  return reinterpret_cast<void*>(stream.stream());
}

}  // namespace

std::string kv_k1_version() {
  return std::string(::kv_k1_version());
}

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
    torch::Tensor& err_out) {
  int idx_dtype = 0;
  int has_t = 0;
  int64_t n_ops = 0;
  check_index_pair(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, n_ops);
  check_cuda_contiguous(err_out, "err_out");
  TORCH_CHECK(err_out.scalar_type() == c10::ScalarType::Int && err_out.numel() >= 1,
              "err_out must be an int32 CUDA tensor with at least 1 element");

  return static_cast<int64_t>(::kv_k1_validate_indices(
      src_slot.data_ptr(),
      dst_slot.data_ptr(),
      has_t ? src_t.value().data_ptr() : nullptr,
      has_t ? dst_t.value().data_ptr() : nullptr,
      idx_dtype,
      n_ops,
      n_src_slots,
      n_dst_slots,
      t_src,
      t_dst,
      has_t,
      check_alias ? 1 : 0,
      err_out.data_ptr<int32_t>(),
      current_cuda_stream(src_slot)));
}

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
    const c10::optional<torch::Tensor>& err_out) {
  TORCH_CHECK(src.is_cuda() && dst.is_cuda(), "src and dst must be CUDA tensors");
  TORCH_CHECK(src.dim() == 6 && dst.dim() == 6,
              "src and dst must be 6D tensors [L, N_slots, H_kv, T, S, D]");
  TORCH_CHECK(mode == MODE_IDENTITY || mode == MODE_QUANT_I8_SYM ||
                  mode == MODE_DEQUANT_I8_SYM,
              "Invalid K1 mode: ", mode);

  int idx_dtype = 0;
  int has_t = 0;
  int64_t n_ops = 0;
  check_index_pair(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, n_ops);
  check_err_out(err_out);

  int data_dtype = 0;
  const void* src_sc_ptr = nullptr;
  void* dst_sc_ptr = nullptr;
  std::vector<int64_t> scale_strides(6, 0);

  if (mode == MODE_IDENTITY) {
    TORCH_CHECK(src.scalar_type() == dst.scalar_type(),
                "identity mode requires matching src/dst dtypes (no silent cast)");
    data_dtype = scalar_to_k1_dtype(src.scalar_type());
  } else if (mode == MODE_QUANT_I8_SYM) {
    data_dtype = scalar_to_k1_dtype(src.scalar_type());
    TORCH_CHECK(dst.scalar_type() == c10::ScalarType::Char,
                "quant_i8_sym mode requires int8 dst");
    TORCH_CHECK(dst_scales.has_value(),
                "quant_i8_sym mode requires dst_scales (float32)");
    const auto& sc = dst_scales.value();
    check_cuda_contiguous(sc, "dst_scales");
    TORCH_CHECK(sc.scalar_type() == c10::ScalarType::Float && sc.dim() == 6,
                "dst_scales must be a 6D float32 CUDA tensor");
    dst_sc_ptr = sc.data_ptr();
    auto sc_st = sc.strides();
    scale_strides.assign(sc_st.begin(), sc_st.end());
  } else {
    TORCH_CHECK(src.scalar_type() == c10::ScalarType::Char,
                "dequant_i8_sym mode requires int8 src");
    data_dtype = scalar_to_k1_dtype(dst.scalar_type());
    TORCH_CHECK(src_scales.has_value(),
                "dequant_i8_sym mode requires src_scales (float32)");
    const auto& sc = src_scales.value();
    check_cuda_contiguous(sc, "src_scales");
    TORCH_CHECK(sc.scalar_type() == c10::ScalarType::Float && sc.dim() == 6,
                "src_scales must be a 6D float32 CUDA tensor");
    src_sc_ptr = sc.data_ptr();
    auto sc_st = sc.strides();
    scale_strides.assign(sc_st.begin(), sc_st.end());
  }

  TORCH_CHECK(src.size(0) == dst.size(0), "L dimension mismatch between src and dst");
  TORCH_CHECK(src.size(2) == dst.size(2), "H_kv dimension mismatch");
  TORCH_CHECK(src.size(4) == dst.size(4), "S dimension mismatch");
  TORCH_CHECK(src.size(5) == dst.size(5), "D dimension mismatch");
  if (mode != MODE_IDENTITY) {
    TORCH_CHECK(group_size > 0 && (src.size(5) % group_size == 0),
                "group_size must divide D evenly for quantized modes");
  }

  auto ss_view = src.strides();
  auto ds_view = dst.strides();
  std::vector<int64_t> src_strides(ss_view.begin(), ss_view.end());
  std::vector<int64_t> dst_strides(ds_view.begin(), ds_view.end());
  const int64_t t_copy = has_t ? 1 : src.size(3);
  if (!has_t) {
    TORCH_CHECK(src.size(3) == dst.size(3),
                "T dimension mismatch when src_t/dst_t are omitted");
  }

  return static_cast<int64_t>(::kv_slot_gather_scatter_6d(
      src.data_ptr(),
      dst.data_ptr(),
      src_sc_ptr,
      dst_sc_ptr,
      src_slot.data_ptr(),
      dst_slot.data_ptr(),
      has_t ? src_t.value().data_ptr() : nullptr,
      has_t ? dst_t.value().data_ptr() : nullptr,
      static_cast<int>(mode),
      data_dtype,
      idx_dtype,
      has_t,
      src.size(0),
      n_ops,
      src.size(2),
      t_copy,
      src.size(4),
      src.size(5),
      group_size,
      src_strides.data(),
      dst_strides.data(),
      (mode == MODE_IDENTITY) ? nullptr : scale_strides.data(),
      strict_finite ? 1 : 0,
      err_out.has_value() ? err_out.value().data_ptr<int32_t>() : nullptr,
      current_cuda_stream(src)));
}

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
    const c10::optional<torch::Tensor>& err_out) {
  check_cuda_contiguous(src_ptrs, "src_ptrs");
  check_cuda_contiguous(dst_ptrs, "dst_ptrs");
  TORCH_CHECK(src_ptrs.scalar_type() == c10::ScalarType::Long &&
                  dst_ptrs.scalar_type() == c10::ScalarType::Long,
              "src_ptrs and dst_ptrs must be int64 CUDA pointer-table tensors");
  TORCH_CHECK(src_ptrs.numel() == L && dst_ptrs.numel() == L,
              "pointer-table length must equal L");
  const auto src_st6 = normalize_strides_6d(src_strides, "src_strides");
  const auto dst_st6 = normalize_strides_6d(dst_strides, "dst_strides");
  std::array<int64_t, 6> sc_st6{};
  TORCH_CHECK(mode == MODE_IDENTITY || mode == MODE_QUANT_I8_SYM ||
                  mode == MODE_DEQUANT_I8_SYM,
              "Invalid K1 mode: ", mode);

  int idx_dtype = 0;
  int has_t = 0;
  int64_t n_ops = 0;
  check_index_pair(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, n_ops);
  check_err_out(err_out);

  const void* const* src_sc_ptrs = nullptr;
  void* const* dst_sc_ptrs = nullptr;
  if (mode == MODE_QUANT_I8_SYM) {
    TORCH_CHECK(dst_scale_ptrs.has_value(),
                "quant_i8_sym pointer-table mode requires dst_scale_ptrs");
    check_cuda_contiguous(dst_scale_ptrs.value(), "dst_scale_ptrs");
    TORCH_CHECK(dst_scale_ptrs.value().scalar_type() == c10::ScalarType::Long &&
                    dst_scale_ptrs.value().numel() == L,
                "dst_scale_ptrs must be int64 CUDA tensor of length L");
    sc_st6 = normalize_strides_6d(scale_strides, "scale_strides");
    dst_sc_ptrs =
        reinterpret_cast<void* const*>(dst_scale_ptrs.value().data_ptr<int64_t>());
  } else if (mode == MODE_DEQUANT_I8_SYM) {
    TORCH_CHECK(src_scale_ptrs.has_value(),
                "dequant_i8_sym pointer-table mode requires src_scale_ptrs");
    check_cuda_contiguous(src_scale_ptrs.value(), "src_scale_ptrs");
    TORCH_CHECK(src_scale_ptrs.value().scalar_type() == c10::ScalarType::Long &&
                    src_scale_ptrs.value().numel() == L,
                "src_scale_ptrs must be int64 CUDA tensor of length L");
    sc_st6 = normalize_strides_6d(scale_strides, "scale_strides");
    src_sc_ptrs = reinterpret_cast<const void* const*>(
        src_scale_ptrs.value().data_ptr<int64_t>());
  }

  return static_cast<int64_t>(::kv_slot_gather_scatter_ptrs(
      reinterpret_cast<const void* const*>(src_ptrs.data_ptr<int64_t>()),
      reinterpret_cast<void* const*>(dst_ptrs.data_ptr<int64_t>()),
      src_sc_ptrs,
      dst_sc_ptrs,
      src_slot.data_ptr(),
      dst_slot.data_ptr(),
      has_t ? src_t.value().data_ptr() : nullptr,
      has_t ? dst_t.value().data_ptr() : nullptr,
      static_cast<int>(mode),
      static_cast<int>(data_dtype),
      idx_dtype,
      has_t,
      L,
      n_ops,
      H_kv,
      T_copy,
      S,
      D,
      group_size,
      src_st6.data(),
      dst_st6.data(),
      (mode == MODE_IDENTITY) ? nullptr : sc_st6.data(),
      strict_finite ? 1 : 0,
      err_out.has_value() ? err_out.value().data_ptr<int32_t>() : nullptr,
      current_cuda_stream(src_ptrs)));
}

}  // namespace branchrt_hf

// Dynamic namespace registration: `TORCH_EXTENSION_NAME` is generated per
// build variant by kernel-builder so multiple versions never collide.
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("kv_k1_version() -> str");
  ops.impl("kv_k1_version", &branchrt_hf::kv_k1_version);

  ops.def(
      "kv_k1_validate_indices("
      "Tensor src_slot, Tensor dst_slot, Tensor? src_t, Tensor? dst_t, "
      "int n_src_slots, int n_dst_slots, int t_src, int t_dst, "
      "bool check_alias, Tensor(a!) err_out) -> int");
  ops.impl("kv_k1_validate_indices", &branchrt_hf::kv_k1_validate_indices);

  ops.def(
      "kv_slot_gather_scatter_6d("
      "Tensor src, Tensor(a!) dst, Tensor? src_scales, Tensor(b!)? dst_scales, "
      "Tensor src_slot, Tensor dst_slot, Tensor? src_t, Tensor? dst_t, "
      "int mode, int group_size, bool strict_finite, Tensor(c!)? err_out) -> int");
  ops.impl("kv_slot_gather_scatter_6d", &branchrt_hf::kv_slot_gather_scatter_6d);

  ops.def(
      "kv_slot_gather_scatter_ptrs("
      "Tensor src_ptrs, Tensor dst_ptrs, Tensor? src_scale_ptrs, Tensor? dst_scale_ptrs, "
      "Tensor src_slot, Tensor dst_slot, Tensor? src_t, Tensor? dst_t, "
      "int mode, int data_dtype, int L, int H_kv, int T_copy, int S, int D, "
      "int group_size, int[] src_strides, int[] dst_strides, int[] scale_strides, "
      "bool strict_finite, Tensor(a!)? err_out) -> int");
  ops.impl("kv_slot_gather_scatter_ptrs", &branchrt_hf::kv_slot_gather_scatter_ptrs);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
