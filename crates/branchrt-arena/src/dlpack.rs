//! DLPack descriptor model and import/export validation (D2, D3).
//!
//! This slice ships the *descriptor* layer: exact DLPack 1.x version/flag
//! headers, dtype/device codes, and fail-closed import validation (device
//! match, dtype, alignment, explicit contiguous strides — never a silent
//! `.contiguous()`). The `extern "C"` `DLManagedTensorVersioned` C-ABI
//! exporter and event-gated idempotent deleter live in `branchrt-cuda-sys`.

use branchrt_core::{BranchError, DType};

/// Upstream `DLPACK_MAJOR_VERSION` (DLPack 1.x ABI).
pub const DLPACK_MAJOR_VERSION: u32 = 1;

/// Upstream `DLPACK_MINOR_VERSION` targeted by BranchRT (matches PyTorch 2.11 `dlpack.h`).
pub const DLPACK_MINOR_VERSION: u32 = 3;

/// `DLPACK_FLAG_BITMASK_READ_ONLY` (`1UL << 0UL`) from upstream `dlpack.h`.
///
/// NOTE: Previously `0x80` in v0.2 stub; corrected to bit 0 to match
/// `DLManagedTensorVersioned` in upstream `dlpack.h`.
pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1_u64 << 0;

/// `DLPACK_FLAG_BITMASK_IS_COPIED` (`1UL << 1UL`) from upstream `dlpack.h`.
///
/// Indicates the tensor is a copy made by the producer and solely owned by the
/// consumer until the deleter runs.
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1_u64 << 1;

/// `DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED` (`1UL << 2UL`) from upstream `dlpack.h`.
pub const DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED: u64 = 1_u64 << 2;

/// Version header mirroring `DLPackVersion` in `DLManagedTensorVersioned`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DlpackVersion {
    /// ABI major version (mismatch forbids inspecting tensor fields other than calling deleter).
    pub major: u32,
    /// Backwards-compatible minor version (adds new enum values without ABI breaks).
    pub minor: u32,
}

impl DlpackVersion {
    /// DLPack 1.0 baseline version.
    pub const V1_0: Self = Self { major: 1, minor: 0 };

    /// Version emitted by BranchRT exporters (`1.3`, ABI-compatible with `1.0`..=`1.3`).
    pub const CURRENT: Self = Self {
        major: DLPACK_MAJOR_VERSION,
        minor: DLPACK_MINOR_VERSION,
    };

    /// Constructs an explicit `(major, minor)` version header.
    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// Returns `true` when `other` shares the same ABI `major` version.
    #[must_use]
    pub const fn is_abi_compatible_with(self, other: Self) -> bool {
        self.major == other.major
    }
}

impl Default for DlpackVersion {
    fn default() -> Self {
        Self::CURRENT
    }
}

/// Bitmask wrapper mirroring `DLManagedTensorVersioned::flags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DlpackFlags(pub u64);

impl DlpackFlags {
    /// No flags set.
    pub const EMPTY: Self = Self(0);
    /// Tensor buffer is read-only (`DLPACK_FLAG_BITMASK_READ_ONLY`).
    pub const READ_ONLY: Self = Self(DLPACK_FLAG_BITMASK_READ_ONLY);
    /// Tensor is a producer-made copy (`DLPACK_FLAG_BITMASK_IS_COPIED`).
    pub const IS_COPIED: Self = Self(DLPACK_FLAG_BITMASK_IS_COPIED);
    /// Sub-byte elements are padded (`DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED`).
    pub const IS_SUBBYTE_TYPE_PADDED: Self = Self(DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED);

    /// Wraps raw bitmask bits.
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Returns the raw bitmask value.
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Returns `true` if `READ_ONLY` is set.
    #[must_use]
    pub const fn is_read_only(self) -> bool {
        (self.0 & DLPACK_FLAG_BITMASK_READ_ONLY) != 0
    }

    /// Returns `true` if `IS_COPIED` is set.
    #[must_use]
    pub const fn is_copied(self) -> bool {
        (self.0 & DLPACK_FLAG_BITMASK_IS_COPIED) != 0
    }

    /// Returns `true` if `IS_SUBBYTE_TYPE_PADDED` is set.
    #[must_use]
    pub const fn is_subbyte_type_padded(self) -> bool {
        (self.0 & DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED) != 0
    }

    /// Sets `READ_ONLY`.
    #[must_use]
    pub const fn with_read_only(self) -> Self {
        Self(self.0 | DLPACK_FLAG_BITMASK_READ_ONLY)
    }

    /// Sets `IS_COPIED`.
    #[must_use]
    pub const fn with_copied(self) -> Self {
        Self(self.0 | DLPACK_FLAG_BITMASK_IS_COPIED)
    }

    /// Sets `IS_SUBBYTE_TYPE_PADDED`.
    #[must_use]
    pub const fn with_subbyte_type_padded(self) -> Self {
        Self(self.0 | DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED)
    }
}

/// Versioned header metadata carried by `DLManagedTensorVersioned`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DlpackHeader {
    /// DLPack ABI version.
    pub version: DlpackVersion,
    /// DLPack bitmask flags.
    pub flags: DlpackFlags,
}

impl DlpackHeader {
    /// Constructs a new header with the given version and flags.
    #[must_use]
    pub const fn new(version: DlpackVersion, flags: DlpackFlags) -> Self {
        Self { version, flags }
    }

    /// Fails closed when `version.major` disagrees with `expected_major`.
    pub fn validate_major(self, expected_major: u32) -> Result<(), BranchError> {
        if self.version.major != expected_major {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "dlpack major version mismatch: expected {expected_major}, found {}.{}",
                    self.version.major, self.version.minor
                ),
            });
        }
        Ok(())
    }
}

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

/// Canonical DLPack `DLDataType` triple `(code, bits, lanes)`.
///
/// This descriptor intentionally admits only dtypes BranchRT can interpret
/// exactly. In particular, `kDLBool` is `(6, 8, 1)`: upstream DLPack uses one
/// byte of storage per boolean element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DlpackDataType {
    /// `DLDataTypeCode` byte.
    pub code: u8,
    /// Bits per lane.
    pub bits: u8,
    /// Vector lanes. BranchRT currently admits exactly one lane.
    pub lanes: u16,
}

impl DlpackDataType {
    const fn new(code: u8, bits: u8) -> Self {
        Self {
            code,
            bits,
            lanes: 1,
        }
    }
}

/// Returns the canonical DLPack dtype triple for an exportable BranchRT dtype.
///
/// FP8 is deliberately not exported yet: upstream has several distinct FP8
/// encodings, and BranchRT has not admitted a specific one at this boundary.
#[must_use]
pub fn dtype_to_dlpack(dtype: DType) -> Option<DlpackDataType> {
    Some(match dtype {
        DType::F64 => DlpackDataType::new(2, 64),
        DType::F32 | DType::Tf32 => DlpackDataType::new(2, 32),
        DType::F16 => DlpackDataType::new(2, 16),
        DType::Bf16 => DlpackDataType::new(4, 16),
        DType::I64 => DlpackDataType::new(0, 64),
        DType::I32 => DlpackDataType::new(0, 32),
        DType::I16 => DlpackDataType::new(0, 16),
        DType::I8 => DlpackDataType::new(0, 8),
        DType::U8 => DlpackDataType::new(1, 8),
        DType::Bool => DlpackDataType::new(6, 8),
        DType::Fp8E4M3 | DType::Fp8E5M2 => return None,
    })
}

/// Parses a canonical DLPack dtype triple, failing closed for unsupported or
/// ambiguous encodings (including the incorrect `(kDLBool, 1 bit)` form).
pub fn dtype_from_dlpack(code: u8, bits: u8, lanes: u16) -> Result<DType, BranchError> {
    if lanes != 1 {
        return Err(BranchError::ShapeOrStrideMismatch {
            detail: format!("unsupported dlpack vector lanes {lanes} (only lanes=1 admitted)"),
        });
    }
    match (code, bits) {
        (2, 64) => Ok(DType::F64),
        (2, 32) => Ok(DType::F32),
        (2, 16) => Ok(DType::F16),
        (4, 16) => Ok(DType::Bf16),
        (0, 64) => Ok(DType::I64),
        (0, 32) => Ok(DType::I32),
        (0, 16) => Ok(DType::I16),
        (0, 8) => Ok(DType::I8),
        (1, 8) => Ok(DType::U8),
        (6, 8) => Ok(DType::Bool),
        _ => Err(BranchError::ShapeOrStrideMismatch {
            detail: format!("unsupported dlpack dtype (code={code}, bits={bits}, lanes={lanes})"),
        }),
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
    /// strides that are present but not exactly row-major-contiguous. This
    /// logical-descriptor form cannot prove backing-allocation bounds; use
    /// [`Self::validate_import_within`] whenever the allocation size is known.
    pub fn validate_import(
        &self,
        expect_device: DlDeviceType,
        expect_device_id: i32,
        expect_dtype: DType,
        min_alignment: usize,
    ) -> Result<(), BranchError> {
        self.validate_import_inner(
            expect_device,
            expect_device_id,
            expect_dtype,
            min_alignment,
            None,
        )
    }

    /// Validates an imported descriptor and checks that
    /// `byte_offset + tensor_bytes` stays inside `allocation_bytes`.
    pub fn validate_import_within(
        &self,
        expect_device: DlDeviceType,
        expect_device_id: i32,
        expect_dtype: DType,
        min_alignment: usize,
        allocation_bytes: u64,
    ) -> Result<(), BranchError> {
        self.validate_import_inner(
            expect_device,
            expect_device_id,
            expect_dtype,
            min_alignment,
            Some(allocation_bytes),
        )
    }

    /// Validates a logical descriptor using DLPack version-dependent rules.
    ///
    /// Before DLPack 1.2, `strides == NULL` meant row-major compact and maps
    /// to `self.strides == None`. Starting with DLPack 1.2, `strides` must be
    /// explicitly present for every tensor with `ndim != 0`.
    pub fn validate_versioned_import(
        &self,
        version: DlpackVersion,
        expect_device: DlDeviceType,
        expect_device_id: i32,
        expect_dtype: DType,
        min_alignment: usize,
        allocation_bytes: Option<u64>,
    ) -> Result<(), BranchError> {
        DlpackHeader::new(version, DlpackFlags::EMPTY).validate_major(DLPACK_MAJOR_VERSION)?;
        if version.minor >= 2 && !self.shape.is_empty() && self.strides.is_none() {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "dlpack {}.{} requires explicit strides for ndim={} (strides == NULL is pre-1.2 only)",
                    version.major,
                    version.minor,
                    self.shape.len()
                ),
            });
        }
        self.validate_import_inner(
            expect_device,
            expect_device_id,
            expect_dtype,
            min_alignment,
            allocation_bytes,
        )
    }

    fn validate_import_inner(
        &self,
        expect_device: DlDeviceType,
        expect_device_id: i32,
        expect_dtype: DType,
        min_alignment: usize,
        allocation_bytes: Option<u64>,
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
        if min_alignment != 0 && !min_alignment.is_power_of_two() {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!("minimum alignment {min_alignment} B is not a power of two"),
            });
        }
        if self.alignment == 0 || !self.alignment.is_power_of_two() {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "base-pointer alignment {} B is not a nonzero power of two",
                    self.alignment
                ),
            });
        }
        let required_align = min_alignment.max(self.dtype.alignment());
        if self.alignment < required_align {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "alignment {} B below required {} B",
                    self.alignment, required_align
                ),
            });
        }
        // `alignment` describes the base pointer. Since it is a multiple of
        // `required_align`, requiring the same modulus for `byte_offset` is
        // equivalent to checking the effective `data + byte_offset` address.
        if !self.byte_offset.is_multiple_of(required_align as u64) {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "byte_offset {} B not aligned to required {} B",
                    self.byte_offset, required_align
                ),
            });
        }
        let mut numel: u64 = 1;
        for &d in &self.shape {
            if d < 0 {
                return Err(BranchError::ShapeOrStrideMismatch {
                    detail: format!("negative dimension {d} in shape {:?}", self.shape),
                });
            }
            numel = numel
                .checked_mul(d as u64)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: "shape product overflow".into(),
                })?;
        }
        let data_bytes =
            self.dtype
                .checked_nbytes(numel)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: "tensor byte size overflow".into(),
                })?;
        let end_bytes =
            self.byte_offset
                .checked_add(data_bytes)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: "byte_offset + tensor byte size overflow".into(),
                })?;
        if let Some(limit) = allocation_bytes {
            if end_bytes > limit {
                return Err(BranchError::ShapeOrStrideMismatch {
                    detail: format!(
                        "dlpack view [ {} .. {} ) exceeds allocation size {limit} B",
                        self.byte_offset, end_bytes
                    ),
                });
            }
        }
        if let Some(strides) = &self.strides {
            if strides.len() != self.shape.len() {
                return Err(BranchError::ShapeOrStrideMismatch {
                    detail: "strides rank mismatch".into(),
                });
            }
            // Empty tensors (`numel == 0`, i.e., any `dim == 0`) address no elements,
            // so framework stride conventions (e.g., 0 vs carried inner product) are accepted.
            if numel > 0 {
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
        self.export_dlpack_flags().bits()
    }

    /// Structured DLPack 1.x versioned flags for export.
    #[must_use]
    pub fn export_dlpack_flags(&self) -> DlpackFlags {
        if self.read_only {
            DlpackFlags::READ_ONLY
        } else {
            DlpackFlags::EMPTY
        }
    }

    /// DLPack version header paired with this descriptor.
    #[must_use]
    pub const fn dlpack_version() -> DlpackVersion {
        DlpackVersion::CURRENT
    }

    /// Returns explicit row-major element strides (required for `ndim != 0` in DLPack >= 1.2).
    pub fn explicit_row_major_strides(&self) -> Result<Vec<i64>, BranchError> {
        if let Some(strides) = &self.strides {
            return Ok(strides.clone());
        }
        let mut out = vec![0_i64; self.shape.len()];
        let mut running: i64 = 1;
        for (idx, dim) in self.shape.iter().enumerate().rev() {
            if *dim < 0 {
                return Err(BranchError::ShapeOrStrideMismatch {
                    detail: format!("negative dimension {dim} in shape {:?}", self.shape),
                });
            }
            out[idx] = running;
            running = running
                .checked_mul(*dim)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: "shape product overflow".into(),
                })?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlpack_1x_flag_bits_match_upstream_header() {
        assert_eq!(DLPACK_MAJOR_VERSION, 1);
        assert_eq!(DLPACK_MINOR_VERSION, 3);
        assert_eq!(DLPACK_FLAG_BITMASK_READ_ONLY, 1);
        assert_eq!(DLPACK_FLAG_BITMASK_IS_COPIED, 2);
        assert_eq!(DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED, 4);

        let flags = DlpackFlags::EMPTY.with_read_only().with_copied();
        assert!(flags.is_read_only());
        assert!(flags.is_copied());
        assert!(!flags.is_subbyte_type_padded());
        assert_eq!(flags.bits(), 0b11);
    }

    #[test]
    fn dlpack_header_version_check_and_explicit_strides() {
        let hdr = DlpackHeader::new(DlpackVersion::V1_0, DlpackFlags::READ_ONLY);
        assert!(hdr.version.is_abi_compatible_with(DlpackVersion::CURRENT));
        hdr.validate_major(1).unwrap();
        assert!(
            DlpackHeader::new(DlpackVersion::new(2, 0), DlpackFlags::EMPTY)
                .validate_major(1)
                .is_err()
        );

        let spec =
            DlTensorSpec::contiguous(DlDeviceType::CudaManaged, 0, DType::F16, vec![2, 3, 4]);
        assert_eq!(spec.explicit_row_major_strides().unwrap(), vec![12, 4, 1]);
        assert_eq!(spec.export_dlpack_flags(), DlpackFlags::EMPTY);
        assert_eq!(
            spec.with_read_only().export_dlpack_flags(),
            DlpackFlags::READ_ONLY
        );

        // Misaligned byte_offset fails closed.
        let mut misaligned = DlTensorSpec::contiguous(DlDeviceType::Cuda, 0, DType::F32, vec![4]);
        misaligned.alignment = 16;
        misaligned.byte_offset = 6;
        assert!(misaligned
            .validate_import(DlDeviceType::Cuda, 0, DType::F32, 16)
            .is_err());

        // Byte-offset overflow fails closed.
        let mut overflow = DlTensorSpec::contiguous(DlDeviceType::Cuda, 0, DType::F32, vec![4]);
        overflow.alignment = 16;
        overflow.byte_offset = u64::MAX - 15;
        assert!(overflow
            .validate_import(DlDeviceType::Cuda, 0, DType::F32, 16)
            .is_err());

        // Negative dimension fails closed.
        let mut neg = DlTensorSpec::contiguous(DlDeviceType::Cuda, 0, DType::F32, vec![2, -1]);
        neg.alignment = 16;
        assert!(neg
            .validate_import(DlDeviceType::Cuda, 0, DType::F32, 16)
            .is_err());

        // Empty (dim == 0) row-major tensor validates cleanly.
        let mut empty = DlTensorSpec::contiguous(DlDeviceType::Cuda, 0, DType::F16, vec![2, 0, 4]);
        empty.alignment = 16;
        empty.strides = Some(vec![0, 4, 1]);
        empty
            .validate_import(DlDeviceType::Cuda, 0, DType::F16, 16)
            .unwrap();
        assert_eq!(empty.explicit_row_major_strides().unwrap(), vec![0, 4, 1]);
        let empty_nostride =
            DlTensorSpec::contiguous(DlDeviceType::Cuda, 0, DType::F16, vec![2, 0, 4]);
        assert_eq!(
            empty_nostride.explicit_row_major_strides().unwrap(),
            vec![0, 4, 1]
        );
    }

    #[test]
    fn dlpack_dtype_mapping_uses_canonical_bool_and_fails_closed() {
        let bool_ty = dtype_to_dlpack(DType::Bool).unwrap();
        assert_eq!((bool_ty.code, bool_ty.bits, bool_ty.lanes), (6, 8, 1));
        assert_eq!(dtype_from_dlpack(6, 8, 1).unwrap(), DType::Bool);
        // DLPack does not define a 1-bit bool storage format; reject rather
        // than silently reinterpret the historical BranchRT mistake.
        assert!(dtype_from_dlpack(6, 1, 1).is_err());
        assert!(dtype_from_dlpack(6, 8, 2).is_err());
        assert_eq!(dtype_to_dlpack(DType::F32).unwrap().code, 2);
        assert_eq!(dtype_to_dlpack(DType::Bf16).unwrap().code, 4);
        // FP8 codes exist upstream, but BranchRT has not admitted a specific
        // FP8 encoding yet, so export stays fail-closed.
        assert!(dtype_to_dlpack(DType::Fp8E4M3).is_none());
        assert!(dtype_to_dlpack(DType::Fp8E5M2).is_none());
    }

    #[test]
    fn versioned_import_requires_explicit_strides_and_checks_bounds() {
        let mut spec = DlTensorSpec::contiguous(DlDeviceType::Cuda, 0, DType::F16, vec![2, 4]);
        spec.alignment = 16;

        // Logical contiguous descriptors remain supported for the legacy
        // pre-1.2 `strides == NULL` convention...
        spec.validate_versioned_import(
            DlpackVersion::V1_0,
            DlDeviceType::Cuda,
            0,
            DType::F16,
            16,
            Some(16),
        )
        .unwrap();
        // ...but DLPack 1.2+ imports must carry explicit stride metadata.
        assert!(spec
            .validate_versioned_import(
                DlpackVersion::CURRENT,
                DlDeviceType::Cuda,
                0,
                DType::F16,
                16,
                Some(16),
            )
            .is_err());

        spec.strides = Some(vec![4, 1]);
        spec.validate_versioned_import(
            DlpackVersion::CURRENT,
            DlDeviceType::Cuda,
            0,
            DType::F16,
            16,
            Some(16),
        )
        .unwrap();
        // 2*4 fp16 elements occupy exactly 16 B; one byte less is out of bounds.
        assert!(spec
            .validate_import_within(DlDeviceType::Cuda, 0, DType::F16, 16, 15)
            .is_err());
        spec.byte_offset = 16;
        spec.validate_import_within(DlDeviceType::Cuda, 0, DType::F16, 16, 32)
            .unwrap();
        assert!(spec
            .validate_import_within(DlDeviceType::Cuda, 0, DType::F16, 16, 31)
            .is_err());

        // Alignment metadata must itself be a nonzero power of two.
        spec.byte_offset = 0;
        spec.alignment = 24;
        assert!(spec
            .validate_import_within(DlDeviceType::Cuda, 0, DType::F16, 16, 16)
            .is_err());
    }
}
