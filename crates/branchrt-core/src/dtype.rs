//! Tensor element types, shapes, and target GPU architecture descriptors.

use std::fmt;

use crate::error::BranchError;

/// Element dtype with exact storage byte sizing and zero implicit upcasts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// IEEE 754 64-bit float.
    F64,
    /// IEEE 754 32-bit float.
    F32,
    /// TensorFloat-32 stored in a 32-bit container (4 bytes).
    Tf32,
    /// Brain Float 16 (2 bytes).
    Bf16,
    /// IEEE 754 16-bit float (2 bytes).
    F16,
    /// 8-bit float E4M3 (1 byte).
    Fp8E4M3,
    /// 8-bit float E5M2 (1 byte).
    Fp8E5M2,
    /// Signed 64-bit integer.
    I64,
    /// Signed 32-bit integer.
    I32,
    /// Signed 16-bit integer.
    I16,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 8-bit integer.
    U8,
    /// Boolean stored as 1 byte per element.
    Bool,
}

impl DType {
    /// Exact storage size in bytes for one element (no implicit promotion).
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::Tf32 | Self::I32 => 4,
            Self::Bf16 | Self::F16 | Self::I16 => 2,
            Self::Fp8E4M3 | Self::Fp8E5M2 | Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    /// Natural element alignment in bytes.
    #[must_use]
    pub const fn alignment(self) -> usize {
        self.byte_size()
    }

    /// Computes total storage bytes for `num_elems` with overflow checking.
    #[must_use]
    pub fn checked_nbytes(self, num_elems: u64) -> Option<u64> {
        num_elems.checked_mul(self.byte_size() as u64)
    }

    /// Returns `true` for floating-point dtypes.
    #[must_use]
    pub const fn is_floating(self) -> bool {
        matches!(
            self,
            Self::F64
                | Self::F32
                | Self::Tf32
                | Self::Bf16
                | Self::F16
                | Self::Fp8E4M3
                | Self::Fp8E5M2
        )
    }

    /// Canonical lowercase dtype label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::Tf32 => "tf32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8E4M3 => "fp8_e4m3",
            Self::Fp8E5M2 => "fp8_e5m2",
            Self::I64 => "i64",
            Self::I32 => "i32",
            Self::I16 => "i16",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::Bool => "bool",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Enforces Invariant M3: rejects silent dtype conversions or upcasts.
pub fn checked_same_dtype(expected: DType, actual: DType) -> Result<(), BranchError> {
    if expected == actual {
        Ok(())
    } else {
        Err(BranchError::ShapeOrStrideMismatch {
            detail: format!(
                "dtype mismatch: expected {expected}, found {actual} (implicit cast forbidden)"
            ),
        })
    }
}

/// Lightweight tensor layout descriptor (no device pointer ownership).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorSpec {
    /// Logical tensor name (for diagnostics and manifests).
    pub name: String,
    /// Storage element dtype.
    pub dtype: DType,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
}

impl TensorSpec {
    /// Constructs a new tensor specification.
    #[must_use]
    pub fn new(name: impl Into<String>, dtype: DType, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
        }
    }

    /// Computes element count with overflow checking.
    #[must_use]
    pub fn num_elements(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1_u64, |acc, &dim| acc.checked_mul(dim as u64))
    }

    /// Computes total storage bytes with overflow checking.
    pub fn checked_bytes(&self) -> Result<u64, BranchError> {
        let elems = self
            .num_elements()
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: format!("element count overflow for tensor {:?}", self.name),
            })?;
        self.dtype
            .checked_nbytes(elems)
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: format!("byte size overflow for tensor {:?}", self.name),
            })
    }
}

/// Target GPU architectures supported by BranchRT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceArch {
    /// DGX Spark GB10 (Blackwell, ARM64, unified memory).
    Gb10Sm121,
    /// Aire L40S (Ada Lovelace, x86-64, discrete VRAM).
    L40sSm89,
    /// Calder H200 NVL (Hopper, x86-64, discrete HBM3e).
    H200Sm90,
    /// Isambard GH200 (Hopper, ARM64, discrete HBM3e pool).
    Gh200Sm90,
}

impl DeviceArch {
    /// CUDA compute capability as `(major, minor)`.
    #[must_use]
    pub const fn sm_version(self) -> (u8, u8) {
        match self {
            Self::Gb10Sm121 => (12, 1),
            Self::L40sSm89 => (8, 9),
            Self::H200Sm90 | Self::Gh200Sm90 => (9, 0),
        }
    }

    /// Canonical SM tag (e.g., `"sm_121"`).
    ///
    /// This is the architecture-normalized control-plane/device identifier. It is
    /// intentionally not always the exact `nvcc` compilation target; use
    /// [`Self::cuda_compile_target`] for compiler invocation metadata.
    #[must_use]
    pub const fn sm_tag(self) -> &'static str {
        match self {
            Self::Gb10Sm121 => "sm_121",
            Self::L40sSm89 => "sm_89",
            Self::H200Sm90 | Self::Gh200Sm90 => "sm_90",
        }
    }

    /// CUDA compilation target for architecture-specific `nvcc` invocations.
    ///
    /// GB10 uses the architecture-specific `sm_121a` target even though the
    /// canonical control-plane tag is `sm_121`. Other supported architectures
    /// currently use their canonical tags directly.
    #[must_use]
    pub const fn cuda_compile_target(self) -> &'static str {
        match self {
            Self::Gb10Sm121 => "sm_121a",
            Self::L40sSm89 => "sm_89",
            Self::H200Sm90 | Self::Gh200Sm90 => "sm_90",
        }
    }

    /// Canonical architecture identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gb10Sm121 => "gb10_sm121",
            Self::L40sSm89 => "l40s_sm89",
            Self::H200Sm90 => "h200_sm90",
            Self::Gh200Sm90 => "gh200_sm90",
        }
    }

    /// Returns `true` when host-pinned staging shares physical DRAM with GPU allocations.
    #[must_use]
    pub const fn is_unified_memory(self) -> bool {
        matches!(self, Self::Gb10Sm121)
    }

    /// Nominal hardware peak memory bandwidth in GB/s, if known for planning metadata.
    ///
    /// Nominal values are specifications, not measured application throughput.
    #[must_use]
    pub const fn nominal_bw_gbs(self) -> Option<f64> {
        match self {
            Self::Gb10Sm121 => Some(273.0),
            Self::L40sSm89 | Self::H200Sm90 | Self::Gh200Sm90 => None,
        }
    }
}

impl fmt::Display for DeviceArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Runtime device descriptor used in manifests and admission checks.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceSpec {
    /// Device index within the host/process.
    pub id: u32,
    /// GPU architecture family.
    pub arch: DeviceArch,
    /// Total GPU-addressable memory capacity in bytes.
    pub vram_bytes: u64,
    /// Whether host-pinned allocations share the same physical pool as `vram_bytes`.
    pub unified_memory: bool,
    /// Optional nominal peak memory bandwidth in GB/s.
    pub nominal_bw_gbs: Option<f64>,
}

impl DeviceSpec {
    /// Builds a device descriptor using the architecture's default unified-memory flag.
    #[must_use]
    pub const fn new(id: u32, arch: DeviceArch, vram_bytes: u64) -> Self {
        Self {
            id,
            arch,
            vram_bytes,
            unified_memory: arch.is_unified_memory(),
            nominal_bw_gbs: arch.nominal_bw_gbs(),
        }
    }
}
