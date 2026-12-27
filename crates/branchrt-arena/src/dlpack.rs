//! DLPack descriptor model and import/export validation (D2, D3).
//!
//! This slice ships the *descriptor* layer: exact DLPack dtype/device codes,
//! the read-only flag, and fail-closed import validation (device match, dtype,
//! alignment, explicit contiguous strides — never a silent `.contiguous()`).
//! The `extern "C"` `DLManagedTensor` plumbing and idempotent deleter wiring
//! (D1) land with the PyO3/`tvm-ffi` bridge where `unsafe` is permitted.

use branchrt_core::{BranchError, DType};

/// `DLPACK_FLAG_BITMASK_READ_ONLY` from `dlpack.h` (`DLManagedTensorVersioned`).
pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 0x80;

/// Subset of `DLDeviceType` relevant to BranchRT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DlDeviceType {
    /// `kDLCPU` = 1.
    Cpu,
    /// `kDLCUDA` = 2.
    Cuda,
    /// `kDLCUDAHost` = 3 (page-locked host memory).
    CudaHost,
    /// `kDLCUDAManaged` = 13 (unified/managed memory, e.g., GB10).
    CudaManaged,
}

impl DlDeviceType {
    /// DLPack integer code.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::Cpu => 1,
            Self::Cuda => 2,
            Self::CudaHost => 3,
            Self::CudaManaged => 13,
        }
    }

    /// Parses a DLPack device code.
    pub fn from_code(code: i32) -> Result<Self, BranchError> {
        match code {
            1 => Ok(Self::Cpu),
            2 => Ok(Self::Cuda),
            3 => Ok(Self::CudaHost),
            13 => Ok(Self::CudaManaged),
            other => Err(BranchError::BackendUnavailable {
                backend: format!("dlpack_device_{other}"),
                fallback: Some("cpu/cuda/cuda_host/cuda_managed".into()),
            }),
        }
    }
}

/// Validated tensor descriptor mirroring `DLTensor` layout fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DlTensorSpec {
    /// Device domain.
    pub device: DlDeviceType,
    /// Device ordinal.
    pub device_id: i32,
    /// Element dtype.
    pub dtype: DType,
    /// Dimensions.
    pub shape: Vec<i64>,
    /// Element strides (`None` = declared contiguous).
    pub strides: Option<Vec<i64>>,
    /// Byte offset into the underlying allocation.
    pub byte_offset: u64,
    /// Base pointer alignment in bytes.
    pub alignment: usize,
    /// `DLPACK_FLAG_BITMASK_READ_ONLY` propagated from an immutable prefix (D3).
    pub read_only: bool,
}

impl DlTensorSpec {
    /// Builds a contiguous spec for `shape`.
    #[must_use]
    pub fn contiguous(device: DlDeviceType, device_id: i32, dtype: DType, shape: Vec<i64>) -> Self {
        Self {
            device,
            device_id,
            dtype,
            shape,
            strides: None,
            byte_offset: 0,
            alignment: dtype.alignment(),
            read_only: false,
        }
    }

    /// Validates an imported descriptor against expected device/dtype (D2).
    ///
    /// Fails closed on: device mismatch, unsupported dtype, misalignment, or
    /// strides that are present but not exactly row-major-contiguous.
    pub fn validate_import(
        &self,
        expect_device: DlDeviceType,
        expect_device_id: i32,
        expect_dtype: DType,
        min_alignment: usize,
    ) -> Result<(), BranchError> {
        if self.device != expect_device || self.device_id != expect_device_id {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "device mismatch: expected {:?}#{expect_device_id}, found {:?}#{}",
                    expect_device, self.device, self.device_id
                ),
            });
        }
        if self.dtype != expect_dtype {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "dtype mismatch: expected {expect_dtype}, found {} (implicit cast forbidden)",
                    self.dtype
                ),
            });
        }
        if self.alignment < min_alignment || self.alignment < self.dtype.alignment() {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "alignment {} B below required {} B",
                    self.alignment,
                    min_alignment.max(self.dtype.alignment())
                ),
            });
        }
        if let Some(strides) = &self.strides {
            if strides.len() != self.shape.len() {
                return Err(BranchError::ShapeOrStrideMismatch {
                    detail: "strides rank mismatch".into(),
                });
            }
            let mut expect: i64 = 1;
            for (d, s) in self.shape.iter().rev().zip(strides.iter().rev()) {
                if *s != expect {
                    return Err(BranchError::ShapeOrStrideMismatch {
                        detail: format!(
                            "non-contiguous strides {strides:?} for shape {:?} (no silent .contiguous())",
                            self.shape
                        ),
                    });
                }
                expect = expect.checked_mul(*d).ok_or(BranchError::InvalidConfig {
                    detail: "shape product overflow".into(),
                })?;
            }
        }
        Ok(())
    }

    /// Marks the descriptor read-only for export of an immutable prefix (D3).
    #[must_use]
    pub fn with_read_only(mut self) -> Self {
        self.read_only = true;
        self
    }

    /// Versioned-managed flags word for export.
    #[must_use]
    pub fn export_flags(&self) -> u64 {
        if self.read_only {
            DLPACK_FLAG_BITMASK_READ_ONLY
        } else {
            0
        }
    }
}
