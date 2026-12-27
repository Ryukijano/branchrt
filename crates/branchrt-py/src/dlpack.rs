//! DLPack descriptor import validation at the Python boundary (D2, D3).
//!
//! This module is the fail-closed gate every imported `__dlpack__` capsule or
//! descriptor must pass before a Rust-owned slab view is built. It reuses
//! `branchrt-arena`'s [`DlTensorSpec`] validation verbatim — device + device
//! id match, dtype match (implicit casts forbidden), alignment floor, and
//! explicit row-major-contiguous strides — and adds the Python-side
//! descriptor parsing plus read-only-flag propagation for immutable prefixes.
//!
//! No `unsafe`, no `DLManagedTensor` `extern "C"` plumbing: the capsule ABI
//! lands with the unsafe-permitted kernel bridge.

use branchrt_arena::dlpack::{DlDeviceType, DlTensorSpec};
use branchrt_core::{BranchError, DType};

/// Minimum data-pointer alignment for imported tensors (kernel-level floor).
pub const MIN_IMPORT_ALIGNMENT: usize = 16;

/// Parsed descriptor as presented by a Python caller (dict or attribute bag).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DlpackImport {
    /// DLPack device code (`kDLCPU`=1, `kDLCUDA`=2, `kDLCUDAHost`=3,
    /// `kDLCUDAManaged`=13).
    pub device_code: i32,
    /// Device ordinal.
    pub device_id: i32,
    /// Element dtype.
    pub dtype: DType,
    /// Dimensions.
    pub shape: Vec<i64>,
    /// Element strides; `None` = declared contiguous.
    pub strides: Option<Vec<i64>>,
    /// Byte offset into the allocation.
    pub byte_offset: u64,
    /// Base pointer alignment in bytes.
    pub alignment: usize,
    /// Producer-declared read-only flag (immutable prefix exports, D3).
    pub read_only: bool,
}

/// Expected import contract for one call site.
#[derive(Debug, Clone, Copy)]
pub struct ImportExpectation {
    /// Required device domain.
    pub device: DlDeviceType,
    /// Required device ordinal.
    pub device_id: i32,
    /// Required dtype (no implicit cast).
    pub dtype: DType,
    /// Minimum pointer alignment (`MIN_IMPORT_ALIGNMENT` at least).
    pub min_alignment: usize,
}

impl DlpackImport {
    /// Converts into the arena descriptor model.
    pub fn to_spec(&self) -> Result<DlTensorSpec, BranchError> {
        let device = DlDeviceType::from_code(self.device_code)?;
        for &d in &self.shape {
            if d < 0 {
                return Err(BranchError::ShapeOrStrideMismatch {
                    detail: format!("negative dimension {d} in dlpack shape"),
                });
            }
        }
        Ok(DlTensorSpec {
            device,
            device_id: self.device_id,
            dtype: self.dtype,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            byte_offset: self.byte_offset,
            alignment: self.alignment,
            read_only: self.read_only,
        })
    }

    /// Full import validation: descriptor parse + contract check (D2).
    ///
    /// Fails closed with [`BranchError::ShapeOrStrideMismatch`] on any
    /// deviation — there is no silent `.contiguous()` or dtype cast path.
    pub fn validate(&self, expect: &ImportExpectation) -> Result<DlTensorSpec, BranchError> {
        let spec = self.to_spec()?;
        spec.validate_import(
            expect.device,
            expect.device_id,
            expect.dtype,
            expect.min_alignment.max(MIN_IMPORT_ALIGNMENT),
        )?;
        Ok(spec)
    }
}

/// Parses a dtype tag into [`DType`].
///
/// Accepts the canonical DLPack `(code, bits)` pairs for the dtypes BranchRT
/// admits, plus convenience strings. Unsupported dtypes fail closed with
/// [`BranchError::ShapeOrStrideMismatch`] (never widened silently).
pub fn parse_dtype(code: i32, bits: u16) -> Result<DType, BranchError> {
    let dtype = match (code, bits) {
        (2, 64) => DType::F64, // kDLFloat
        (2, 32) => DType::F32,
        (2, 16) => DType::F16,
        (4, 16) => DType::Bf16, // kDLBfloat
        (0, 64) => DType::I64,  // kDLInt
        (0, 32) => DType::I32,
        (0, 16) => DType::I16,
        (0, 8) => DType::I8,
        (1, 8) => DType::U8,            // kDLUInt
        (6, 1) | (6, 8) => DType::Bool, // kDLBool (bits=1 in spec, 8 tolerated)
        _ => {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!("unsupported dlpack dtype (code={code}, bits={bits})"),
            })
        }
    };
    Ok(dtype)
}

/// DLPack `(code, bits)` pair for an exported [`DType`].
#[must_use]
pub fn dtype_code(dtype: DType) -> Option<(i32, u16)> {
    Some(match dtype {
        DType::F64 => (2, 64),
        DType::F32 | DType::Tf32 => (2, 32),
        DType::F16 => (2, 16),
        DType::Bf16 => (4, 16),
        DType::I64 => (0, 64),
        DType::I32 => (0, 32),
        DType::I16 => (0, 16),
        DType::I8 => (0, 8),
        DType::U8 => (1, 8),
        DType::Bool => (6, 1),
        // FP8 has DLPack codes (kDLFloat8_e4m3fn=8 etc.) but is not yet
        // admitted at the Python boundary.
        DType::Fp8E4M3 | DType::Fp8E5M2 => return None,
    })
}
