//! DLPack 1.x (`"dltensor_versioned"` / `DLManagedTensorVersioned`) bridge.
//!
//! Pure-Rust inspection and fail-closed validation helpers wrap
//! [`branchrt_cuda_sys::validate_managed_tensor_versioned`] and translate
//! [`CudaError`] into [`BranchError`]. Under `--features python`,
//! [`py_capsule`] exposes read-only `PyCapsule` inspection/validation entry
//! points that verify the `"dltensor_versioned"` capsule name without taking
//! ownership or invoking the producer deleter.

use branchrt_arena::dlpack::DlDeviceType;
use branchrt_core::BranchError;
use branchrt_cuda_sys::{
    validate_managed_tensor_versioned, CudaError, DlManagedTensorVersioned,
    DLPACK_FLAG_BITMASK_IS_COPIED, DLPACK_FLAG_BITMASK_READ_ONLY, DLPACK_MAJOR_VERSION,
};

/// Summarized view metadata extracted from a `DLManagedTensorVersioned`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapsuleViewSummary {
    /// DLPack ABI major version (`1` for DLPack 1.x).
    pub version_major: u32,
    /// DLPack ABI minor version.
    pub version_minor: u32,
    /// Raw `DLManagedTensorVersioned.flags` bitmask.
    pub flags: u64,
    /// Whether `DLPACK_FLAG_BITMASK_READ_ONLY` (`0x01`) is set.
    pub read_only: bool,
    /// Whether `DLPACK_FLAG_BITMASK_IS_COPIED` (`0x02`) is set.
    pub is_copied: bool,
    /// DLPack `DLDeviceType` integer code (`1` = CPU, `2` = CUDA, `3` = CUDAHost, `13` = CUDAManaged).
    pub device_type: i32,
    /// Device ordinal.
    pub device_id: i32,
    /// `DLDataTypeCode` byte (`0` = Int, `1` = UInt, `2` = Float, `4` = Bfloat, `6` = Bool).
    pub dtype_code: u8,
    /// Bits per lane.
    pub dtype_bits: u8,
    /// Vector lanes (`1` for canonical scalar dtypes).
    pub dtype_lanes: u16,
    /// Tensor dimensions in elements.
    pub shape: Vec<i64>,
    /// Explicit element strides when `strides` is non-null and `ndim > 0`; `None` otherwise.
    pub strides: Option<Vec<i64>>,
    /// Byte offset relative to `dl_tensor.data`.
    pub byte_offset: u64,
    /// Total tensor payload size in bytes (`numel * dtype.itemsize_bytes()`).
    pub data_bytes: u64,
}

/// Returns `true` when `branchrt-cuda-sys` was compiled with CUDA support.
#[must_use]
pub const fn cuda_dlpack_available() -> bool {
    branchrt_cuda_sys::has_cuda_backend()
}

/// Inspects a `DLManagedTensorVersioned` without taking ownership or calling its deleter.
///
/// Fails closed on null pointers, unsupported major versions, negative `ndim`,
/// invalid dtype dimensions (`bits == 0` or `lanes == 0`), negative shape
/// dimensions, integer overflow, or null `data` for non-empty tensors.
///
/// # Safety
///
/// `managed` must be null or point to a valid, readable
/// [`DlManagedTensorVersioned`] whose `dl_tensor.shape` and `dl_tensor.strides`
/// pointers (when non-null and `ndim > 0`) remain valid for `ndim` elements for
/// the duration of this call.
pub unsafe fn inspect_managed_tensor_versioned(
    managed: *const DlManagedTensorVersioned,
) -> Result<CapsuleViewSummary, BranchError> {
    if managed.is_null() {
        return Err(BranchError::ShapeOrStrideMismatch {
            detail: "DLManagedTensorVersioned pointer is null".into(),
        });
    }

    // SAFETY: Caller guarantees `managed` points to a valid, readable `DlManagedTensorVersioned`.
    let m = unsafe { &*managed };
    if m.version.major != DLPACK_MAJOR_VERSION {
        return Err(BranchError::ShapeOrStrideMismatch {
            detail: format!(
                "unsupported dlpack major version {}.{} (expected {DLPACK_MAJOR_VERSION}.x)",
                m.version.major, m.version.minor
            ),
        });
    }

    let t = &m.dl_tensor;
    if t.ndim < 0 {
        return Err(BranchError::ShapeOrStrideMismatch {
            detail: format!("negative dlpack ndim: {}", t.ndim),
        });
    }
    if t.dtype.bits == 0 || t.dtype.lanes == 0 {
        return Err(BranchError::ShapeOrStrideMismatch {
            detail: format!(
                "invalid dlpack dtype (code={}, bits={}, lanes={})",
                t.dtype.code, t.dtype.bits, t.dtype.lanes
            ),
        });
    }

    let ndim = t.ndim as usize;
    let (shape, strides, numel) = if ndim == 0 {
        (Vec::new(), None, 1_u64)
    } else {
        if t.shape.is_null() {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: "dlpack shape pointer is null for ndim > 0".into(),
            });
        }
        // SAFETY: `ndim > 0`, `t.shape` is non-null, and caller guarantees `ndim` readable elements.
        let shape_slice = unsafe { std::slice::from_raw_parts(t.shape, ndim) };
        let mut total = 1_u64;
        for &d in shape_slice {
            if d < 0 {
                return Err(BranchError::ShapeOrStrideMismatch {
                    detail: format!("negative dimension {d} in dlpack shape {shape_slice:?}"),
                });
            }
            total =
                total
                    .checked_mul(d as u64)
                    .ok_or_else(|| BranchError::ShapeOrStrideMismatch {
                        detail: "integer overflow computing dlpack element count".into(),
                    })?;
        }
        let strides = if t.strides.is_null() {
            None
        } else {
            // SAFETY: `ndim > 0`, `t.strides` is non-null, and caller guarantees `ndim` readable elements.
            Some(unsafe { std::slice::from_raw_parts(t.strides, ndim) }.to_vec())
        };
        (shape_slice.to_vec(), strides, total)
    };

    let data_bytes = numel
        .checked_mul(t.dtype.itemsize_bytes() as u64)
        .ok_or_else(|| BranchError::ShapeOrStrideMismatch {
            detail: "integer overflow computing dlpack data_bytes".into(),
        })?;
    t.byte_offset
        .checked_add(data_bytes)
        .ok_or_else(|| BranchError::ShapeOrStrideMismatch {
            detail: "integer overflow computing dlpack view end offset".into(),
        })?;

    if numel > 0 && t.data.is_null() {
        return Err(BranchError::ShapeOrStrideMismatch {
            detail: "dlpack data pointer is null for non-empty tensor".into(),
        });
    }

    Ok(CapsuleViewSummary {
        version_major: m.version.major,
        version_minor: m.version.minor,
        flags: m.flags,
        read_only: (m.flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0,
        is_copied: (m.flags & DLPACK_FLAG_BITMASK_IS_COPIED) != 0,
        device_type: t.device.device_type,
        device_id: t.device.device_id,
        dtype_code: t.dtype.code,
        dtype_bits: t.dtype.bits,
        dtype_lanes: t.dtype.lanes,
        shape,
        strides,
        byte_offset: t.byte_offset,
        data_bytes,
    })
}

fn cuda_error_to_branch_error(err: CudaError) -> BranchError {
    match err {
        CudaError::Unavailable { reason } => BranchError::BackendUnavailable {
            backend: "cuda".into(),
            fallback: Some(reason),
        },
        other => BranchError::ShapeOrStrideMismatch {
            detail: other.to_string(),
        },
    }
}

/// Validates a `DLManagedTensorVersioned` against Python-boundary expectations.
///
/// Delegates to [`branchrt_cuda_sys::validate_managed_tensor_versioned`] and
/// converts [`CudaError`] into [`BranchError::ShapeOrStrideMismatch`] (or
/// [`BranchError::BackendUnavailable`] when `expected_device_code` is
/// unsupported).
///
/// # Safety
///
/// `managed` must be null or point to a valid, readable
/// [`DlManagedTensorVersioned`] whose `dl_tensor.shape` and `dl_tensor.strides`
/// pointers (when non-null and `ndim > 0`) remain valid for `ndim` elements for
/// the duration of this call.
pub unsafe fn validate_managed_tensor_for_python(
    managed: *const DlManagedTensorVersioned,
    expected_device_code: i32,
    expected_device_id: i32,
    allocation_bytes: usize,
    min_alignment: usize,
) -> Result<CapsuleViewSummary, BranchError> {
    DlDeviceType::from_code(expected_device_code)?;
    // SAFETY: Caller guarantees `managed` and its shape/strides arrays are readable for this call.
    let _validated = unsafe {
        validate_managed_tensor_versioned(
            managed,
            expected_device_code,
            expected_device_id,
            allocation_bytes,
            min_alignment,
        )
    }
    .map_err(cuda_error_to_branch_error)?;

    // SAFETY: `validate_managed_tensor_versioned` succeeded on `managed`.
    unsafe { inspect_managed_tensor_versioned(managed) }
}

/// PyO3 `PyCapsule` entry points for `"dltensor_versioned"` inspection and validation.
#[cfg(feature = "python")]
pub mod py_capsule {
    use pyo3::exceptions::PyTypeError;
    use pyo3::prelude::*;
    use pyo3::types::{PyCapsule, PyCapsuleMethods, PyDict};

    use branchrt_core::BranchError;
    use branchrt_cuda_sys::DlManagedTensorVersioned;

    use super::{
        cuda_dlpack_available, inspect_managed_tensor_versioned,
        validate_managed_tensor_for_python, CapsuleViewSummary,
    };
    use crate::errors::StructuredError;

    fn branch_err_to_py(py: Python<'_>, e: &BranchError) -> PyErr {
        let s = StructuredError::from(e);
        let err = crate::python::BranchErrorPy::new_err(s.message.clone());
        let _ = err.value(py).setattr("code", s.code);
        let _ = err
            .value(py)
            .setattr("suggested_action", s.suggested_action);
        let _ = err.value(py).setattr("retryable", s.retryable);
        err
    }

    fn extract_versioned_capsule_ptr(
        capsule: &Bound<'_, PyAny>,
    ) -> PyResult<Result<*const DlManagedTensorVersioned, BranchError>> {
        let cap = capsule
            .downcast::<PyCapsule>()
            .map_err(|_| PyTypeError::new_err("expected a DLPack PyCapsule"))?;
        let name = cap.name()?;
        if name != Some(c"dltensor_versioned") {
            let found = name.map(|n| n.to_string_lossy().into_owned());
            return Ok(Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "expected DLPack capsule named 'dltensor_versioned', got {found:?}"
                ),
            }));
        }
        if !cap.is_valid() {
            return Ok(Err(BranchError::ShapeOrStrideMismatch {
                detail: "DLPack PyCapsule is invalid or has null pointer".into(),
            }));
        }
        let ptr = cap.pointer();
        if ptr.is_null() {
            return Ok(Err(BranchError::ShapeOrStrideMismatch {
                detail: "DLPack PyCapsule pointer is null".into(),
            }));
        }
        Ok(Ok(ptr.cast::<DlManagedTensorVersioned>()))
    }

    /// Converts a [`CapsuleViewSummary`] into a Python `dict`.
    pub fn summary_to_pydict(py: Python<'_>, summary: &CapsuleViewSummary) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("version_major", summary.version_major)?;
        d.set_item("version_minor", summary.version_minor)?;
        d.set_item("flags", summary.flags)?;
        d.set_item("read_only", summary.read_only)?;
        d.set_item("is_copied", summary.is_copied)?;
        d.set_item("device_type", summary.device_type)?;
        d.set_item("device_id", summary.device_id)?;
        d.set_item("dtype_code", summary.dtype_code)?;
        d.set_item("dtype_bits", summary.dtype_bits)?;
        d.set_item("dtype_lanes", summary.dtype_lanes)?;
        d.set_item("shape", summary.shape.clone())?;
        d.set_item("strides", summary.strides.clone())?;
        d.set_item("byte_offset", summary.byte_offset)?;
        d.set_item("data_bytes", summary.data_bytes)?;
        Ok(d.unbind())
    }

    /// Pure-Rust core helper for inspecting a `"dltensor_versioned"` `PyCapsule`.
    pub fn inspect_dlpack_capsule_core(
        capsule: &Bound<'_, PyAny>,
    ) -> PyResult<Result<CapsuleViewSummary, BranchError>> {
        let ptr = match extract_versioned_capsule_ptr(capsule)? {
            Ok(p) => p,
            Err(e) => return Ok(Err(e)),
        };
        // SAFETY: `capsule` holds a live `"dltensor_versioned"` `DLManagedTensorVersioned*`
        // for the GIL-held duration of this call; we do not take ownership or invoke its deleter.
        Ok(unsafe { inspect_managed_tensor_versioned(ptr) })
    }

    /// Pure-Rust core helper for validating a `"dltensor_versioned"` `PyCapsule`.
    pub fn validate_dlpack_capsule_core(
        capsule: &Bound<'_, PyAny>,
        expected_device_code: i32,
        expected_device_id: i32,
        allocation_bytes: usize,
        min_alignment: usize,
    ) -> PyResult<Result<CapsuleViewSummary, BranchError>> {
        let ptr = match extract_versioned_capsule_ptr(capsule)? {
            Ok(p) => p,
            Err(e) => return Ok(Err(e)),
        };
        // SAFETY: `capsule` holds a live `"dltensor_versioned"` `DLManagedTensorVersioned*`
        // for the GIL-held duration of this call; we do not take ownership or invoke its deleter.
        Ok(unsafe {
            validate_managed_tensor_for_python(
                ptr,
                expected_device_code,
                expected_device_id,
                allocation_bytes,
                min_alignment,
            )
        })
    }

    /// Inspects a `"dltensor_versioned"` `PyCapsule` without taking ownership.
    #[pyfunction]
    pub fn inspect_dlpack_capsule(
        py: Python<'_>,
        capsule: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyDict>> {
        match inspect_dlpack_capsule_core(capsule)? {
            Ok(summary) => summary_to_pydict(py, &summary),
            Err(e) => Err(branch_err_to_py(py, &e)),
        }
    }

    /// Validates a `"dltensor_versioned"` `PyCapsule` against device, allocation size, and alignment.
    #[pyfunction]
    pub fn validate_dlpack_capsule(
        py: Python<'_>,
        capsule: &Bound<'_, PyAny>,
        expected_device_code: i32,
        expected_device_id: i32,
        allocation_bytes: usize,
        min_alignment: usize,
    ) -> PyResult<Py<PyDict>> {
        match validate_dlpack_capsule_core(
            capsule,
            expected_device_code,
            expected_device_id,
            allocation_bytes,
            min_alignment,
        )? {
            Ok(summary) => summary_to_pydict(py, &summary),
            Err(e) => Err(branch_err_to_py(py, &e)),
        }
    }

    /// Returns `true` when `branchrt-cuda-sys` was compiled with CUDA support.
    #[pyfunction]
    #[pyo3(name = "cuda_dlpack_available")]
    pub fn cuda_dlpack_available_py() -> bool {
        cuda_dlpack_available()
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::ptr;

    use branchrt_core::ErrorCode;
    use branchrt_cuda_sys::{
        DlDataType, DlDevice, DlManagedTensorVersioned, DlPackVersion, DlTensor,
        DLPACK_FLAG_BITMASK_IS_COPIED, DLPACK_FLAG_BITMASK_READ_ONLY, DLPACK_MAJOR_VERSION,
        DLPACK_MINOR_VERSION, K_DL_BOOL, K_DL_CPU, K_DL_CUDA, K_DL_FLOAT,
    };

    use super::*;

    #[repr(align(64))]
    struct AlignedBuf([u8; 256]);

    struct SyntheticTensor {
        _buf: AlignedBuf,
        shape: Vec<i64>,
        strides: Option<Vec<i64>>,
        managed: DlManagedTensorVersioned,
    }

    impl SyntheticTensor {
        fn new(
            shape: Vec<i64>,
            strides: Option<Vec<i64>>,
            dtype: DlDataType,
            device_type: i32,
            device_id: i32,
            flags: u64,
            byte_offset: u64,
        ) -> Self {
            let mut st = Self {
                _buf: AlignedBuf([0_u8; 256]),
                shape,
                strides,
                managed: DlManagedTensorVersioned {
                    version: DlPackVersion {
                        major: DLPACK_MAJOR_VERSION,
                        minor: DLPACK_MINOR_VERSION,
                    },
                    manager_ctx: ptr::null_mut(),
                    deleter: None,
                    flags,
                    dl_tensor: DlTensor {
                        data: ptr::null_mut(),
                        device: DlDevice {
                            device_type,
                            device_id,
                        },
                        ndim: 0,
                        dtype,
                        shape: ptr::null_mut(),
                        strides: ptr::null_mut(),
                        byte_offset,
                    },
                },
            };
            st.refresh_ptrs();
            st
        }

        fn refresh_ptrs(&mut self) {
            let ndim = self.shape.len() as i32;
            self.managed.dl_tensor.ndim = ndim;
            self.managed.dl_tensor.data = self._buf.0.as_mut_ptr().cast::<c_void>();
            self.managed.dl_tensor.shape = if self.shape.is_empty() {
                ptr::null_mut()
            } else {
                self.shape.as_mut_ptr()
            };
            self.managed.dl_tensor.strides = match self.strides.as_mut() {
                Some(s) if !s.is_empty() => s.as_mut_ptr(),
                _ => ptr::null_mut(),
            };
        }

        fn as_ptr(&self) -> *const DlManagedTensorVersioned {
            &raw const self.managed
        }
    }

    #[test]
    fn valid_dlpack_1_3_contiguous_preserves_read_only() {
        let mut st = SyntheticTensor::new(
            vec![2, 4],
            Some(vec![4, 1]),
            DlDataType::F32,
            K_DL_CUDA,
            0,
            DLPACK_FLAG_BITMASK_READ_ONLY | DLPACK_FLAG_BITMASK_IS_COPIED,
            0,
        );
        st.refresh_ptrs();

        let summary =
            unsafe { validate_managed_tensor_for_python(st.as_ptr(), K_DL_CUDA, 0, 256, 16) }
                .expect("valid contiguous tensor must pass");
        assert_eq!(summary.version_major, 1);
        assert_eq!(summary.version_minor, 3);
        assert_eq!(
            summary.flags,
            DLPACK_FLAG_BITMASK_READ_ONLY | DLPACK_FLAG_BITMASK_IS_COPIED
        );
        assert!(summary.read_only);
        assert!(summary.is_copied);
        assert_eq!(summary.device_type, K_DL_CUDA);
        assert_eq!(summary.device_id, 0);
        assert_eq!(summary.dtype_code, K_DL_FLOAT);
        assert_eq!(summary.dtype_bits, 32);
        assert_eq!(summary.dtype_lanes, 1);
        assert_eq!(summary.shape, vec![2, 4]);
        assert_eq!(summary.strides, Some(vec![4, 1]));
        assert_eq!(summary.byte_offset, 0);
        assert_eq!(summary.data_bytes, 32);
    }

    #[test]
    fn rejects_major_version_not_one() {
        let mut st = SyntheticTensor::new(
            vec![2, 4],
            Some(vec![4, 1]),
            DlDataType::F32,
            K_DL_CPU,
            0,
            0,
            0,
        );
        st.managed.version.major = 2;

        let err = unsafe { validate_managed_tensor_for_python(st.as_ptr(), K_DL_CPU, 0, 256, 16) }
            .expect_err("major version != 1 must be rejected");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);

        let inspect_err = unsafe { inspect_managed_tensor_versioned(st.as_ptr()) }
            .expect_err("inspect must also reject major version != 1");
        assert_eq!(inspect_err.code(), ErrorCode::ShapeOrStrideMismatch);
    }

    #[test]
    fn rejects_unknown_flag_bits() {
        let st = SyntheticTensor::new(
            vec![2, 4],
            Some(vec![4, 1]),
            DlDataType::F32,
            K_DL_CPU,
            0,
            0x80,
            0,
        );
        let err = unsafe { validate_managed_tensor_for_python(st.as_ptr(), K_DL_CPU, 0, 256, 16) }
            .expect_err("unknown flag bit 0x80 must be rejected");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);
    }

    #[test]
    fn bool_dtype_rejects_1bit_and_accepts_8bit() {
        let bad_bool = SyntheticTensor::new(
            vec![4],
            Some(vec![1]),
            DlDataType {
                code: K_DL_BOOL,
                bits: 1,
                lanes: 1,
            },
            K_DL_CPU,
            0,
            0,
            0,
        );
        let err =
            unsafe { validate_managed_tensor_for_python(bad_bool.as_ptr(), K_DL_CPU, 0, 256, 1) }
                .expect_err("(kDLBool, 1, 1) must be rejected");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);

        let good_bool =
            SyntheticTensor::new(vec![4], Some(vec![1]), DlDataType::BOOL, K_DL_CPU, 0, 0, 0);
        let summary =
            unsafe { validate_managed_tensor_for_python(good_bool.as_ptr(), K_DL_CPU, 0, 256, 1) }
                .expect("(kDLBool, 8, 1) must be accepted");
        assert_eq!(summary.dtype_code, K_DL_BOOL);
        assert_eq!(summary.dtype_bits, 8);
        assert_eq!(summary.dtype_lanes, 1);
        assert_eq!(summary.data_bytes, 4);
    }

    #[test]
    fn rejects_missing_strides_when_ndim_positive() {
        let st = SyntheticTensor::new(vec![2, 4], None, DlDataType::F32, K_DL_CPU, 0, 0, 0);
        let err = unsafe { validate_managed_tensor_for_python(st.as_ptr(), K_DL_CPU, 0, 256, 16) }
            .expect_err("null strides for ndim > 0 must be rejected");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);
    }

    #[test]
    fn rejects_non_contiguous_strides() {
        let st = SyntheticTensor::new(
            vec![2, 4],
            Some(vec![1, 2]),
            DlDataType::F32,
            K_DL_CPU,
            0,
            0,
            0,
        );
        let err = unsafe { validate_managed_tensor_for_python(st.as_ptr(), K_DL_CPU, 0, 256, 16) }
            .expect_err("transposed non-contiguous strides must be rejected");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);
    }

    #[test]
    fn rejects_oob_byte_offset_plus_data_bytes() {
        let st = SyntheticTensor::new(
            vec![2, 4],
            Some(vec![4, 1]),
            DlDataType::F32,
            K_DL_CPU,
            0,
            0,
            240,
        );
        let err = unsafe { validate_managed_tensor_for_python(st.as_ptr(), K_DL_CPU, 0, 256, 16) }
            .expect_err("240 + 32 > 256 must be rejected");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);
    }

    #[test]
    fn rejects_misaligned_effective_address() {
        let st = SyntheticTensor::new(
            vec![2, 4],
            Some(vec![4, 1]),
            DlDataType::F32,
            K_DL_CPU,
            0,
            0,
            2,
        );
        let err = unsafe { validate_managed_tensor_for_python(st.as_ptr(), K_DL_CPU, 0, 256, 16) }
            .expect_err("byte_offset=2 misaligns effective address");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);
    }

    #[test]
    fn accepts_empty_tensor_zero_dim() {
        let mut st = SyntheticTensor::new(
            vec![0, 4],
            Some(vec![4, 1]),
            DlDataType::F32,
            K_DL_CPU,
            0,
            0,
            0,
        );
        st.managed.dl_tensor.data = ptr::null_mut();

        let summary =
            unsafe { validate_managed_tensor_for_python(st.as_ptr(), K_DL_CPU, 0, 0, 16) }
                .expect("empty tensor (dim == 0) with null data must be accepted");
        assert_eq!(summary.shape, vec![0, 4]);
        assert_eq!(summary.data_bytes, 0);
    }

    #[test]
    fn unsupported_device_code_returns_backend_unavailable() {
        let st = SyntheticTensor::new(
            vec![2, 4],
            Some(vec![4, 1]),
            DlDataType::F32,
            K_DL_CPU,
            0,
            0,
            0,
        );
        let err = unsafe { validate_managed_tensor_for_python(st.as_ptr(), 99, 0, 256, 16) }
            .expect_err("unsupported expected device code must fail");
        assert_eq!(err.code(), ErrorCode::BackendUnavailable);
    }

    #[test]
    fn inspect_fails_closed_on_null_negative_ndim_and_overflow() {
        let err = unsafe { inspect_managed_tensor_versioned(ptr::null()) }
            .expect_err("null pointer must fail");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);

        let mut st = SyntheticTensor::new(
            vec![2, 4],
            Some(vec![4, 1]),
            DlDataType::F32,
            K_DL_CPU,
            0,
            0,
            0,
        );
        st.managed.dl_tensor.ndim = -1;
        let err = unsafe { inspect_managed_tensor_versioned(st.as_ptr()) }
            .expect_err("negative ndim must fail");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);

        let mut st_ovf = SyntheticTensor::new(
            vec![i64::MAX, 2],
            Some(vec![2, 1]),
            DlDataType::F32,
            K_DL_CPU,
            0,
            0,
            0,
        );
        st_ovf.refresh_ptrs();
        let err = unsafe { inspect_managed_tensor_versioned(st_ovf.as_ptr()) }
            .expect_err("numel overflow must fail");
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);

        let _ = cuda_dlpack_available();
    }
}
