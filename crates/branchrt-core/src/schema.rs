//! Control-plane state schema IR compiled into a flat SoA data-plane layout.
//!
//! [`StateSchema`] is constructed and strictly validated once at session
//! initialization (control plane). [`StateSchema::compile`] lowers it into a
//! flat structure-of-arrays [`CompiledStateLayout`] with precomputed byte
//! offsets, alignments, page-alignment flags, and fork semantics. Data-plane
//! callers address state entries with compact [`ComponentSlot`] (`u16`) and
//! [`BranchSlot`] (`u32`) handles without allocating `Vec<StateComponent>` on
//! hot paths.

use std::collections::BTreeSet;
use std::fmt;

use crate::dtype::DType;
use crate::error::BranchError;
use crate::ids::BranchId;
use crate::ledger::MemoryBuckets;
use crate::policy::{ForkSemantics, OptimizationLayer, PrefixInvariance, StateComponentKind};

/// RoboJEPA-22M logical tokens per frame (2-view 240p).
pub const ROBOJEPA_22M_TOKENS_PER_FRAME: u32 = 602;
/// Default KV page size (tokens per page) for paged world-model KV layouts.
pub const ROBOJEPA_22M_KV_PAGE_TOKENS: u32 = 16;
/// RoboJEPA-22M padded KV stride (`38 * 16 = 608`).
pub const ROBOJEPA_22M_PADDED_STRIDE: u32 = 608;

/// V-JEPA 2-AC visual patch tokens per frame (`16 * 16 = 256`).
pub const VJEPA2_AC_VISUAL_PATCHES: u32 = 256;
/// V-JEPA 2-AC interleaved tokens per unit without extrinsics (`[a, s, x]`).
pub const VJEPA2_AC_TOKENS_NO_EXTRINSICS: u32 = 258;
/// V-JEPA 2-AC interleaved tokens per unit with extrinsics (`[a, s, e, x]`).
pub const VJEPA2_AC_TOKENS_WITH_EXTRINSICS: u32 = 259;
/// Default KV page size (tokens per page) used for V-JEPA 2-AC alignment checks.
pub const VJEPA2_AC_KV_PAGE_TOKENS: u32 = 16;

/// LeWorldModel PushT logical `[CLS]` tokens per frame.
pub const LEWM_PUSHT_TOKENS_PER_FRAME: u32 = 1;
/// LeWorldModel PushT sliding-window frame history length.
pub const LEWM_PUSHT_HISTORY_SIZE: u32 = 3;
/// LeWorldModel PushT latent embedding dimension.
pub const LEWM_PUSHT_LATENT_DIM: u32 = 192;
/// LeWorldModel PushT action vector dimension.
pub const LEWM_PUSHT_ACTION_DIM: u32 = 2;

/// Compact zero-allocation component index used on the data plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComponentSlot(pub u16);

impl ComponentSlot {
    /// Creates a new component slot index.
    #[must_use]
    pub const fn new(raw: u16) -> Self {
        Self(raw)
    }

    /// Returns the underlying `u16` slot index.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }

    /// Returns the slot index widened to `usize` for slice indexing.
    #[must_use]
    pub const fn as_index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for ComponentSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "slot-{}", self.0)
    }
}

/// Compact 32-bit branch index for flat data-plane offset arithmetic.
///
/// Complements [`BranchId`] (`u64`) without changing existing public ID types;
/// use [`BranchSlot::try_from_branch_id`] at the control/data-plane boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BranchSlot(pub u32);

impl BranchSlot {
    /// Creates a new compact branch slot index.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the underlying `u32` branch slot.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Widens the branch slot to `u64` for checked byte-offset math.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0 as u64
    }

    /// Converts a `u64` [`BranchId`] into a compact `u32` [`BranchSlot`],
    /// failing closed on overflow.
    pub fn try_from_branch_id(id: BranchId) -> Result<Self, BranchError> {
        u32::try_from(id.get())
            .map(Self)
            .map_err(|_| BranchError::InvalidConfig {
                detail: format!("branch id {} exceeds compact BranchSlot(u32) range", id),
            })
    }
}

impl fmt::Display for BranchSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bslot-{}", self.0)
    }
}

/// Returns the smallest multiple of `align` greater than or equal to `value`.
///
/// `align` must be a non-zero power of two; fails closed on invalid alignment
/// or `u64` overflow.
pub fn checked_align_up(value: u64, align: u64) -> Result<u64, BranchError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(BranchError::InvalidConfig {
            detail: format!("alignment must be a non-zero power of two, found {align}"),
        });
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| BranchError::InvalidConfig {
            detail: format!("alignment overflow aligning {value} to {align}"),
        })
}

/// Rounds `tokens` up to the next exact multiple of `page_tokens`.
pub fn next_aligned_tokens(tokens: u32, page_tokens: u32) -> Result<u32, BranchError> {
    if page_tokens == 0 {
        return Err(BranchError::InvalidConfig {
            detail: "page_tokens must be greater than zero".to_string(),
        });
    }
    let rem = tokens % page_tokens;
    if rem == 0 {
        return Ok(tokens);
    }
    tokens
        .checked_add(page_tokens - rem)
        .ok_or_else(|| BranchError::InvalidConfig {
            detail: format!("token alignment overflow for tokens={tokens}, page={page_tokens}"),
        })
}

/// Returns the exact interleaved tokens per unit for V-JEPA 2-AC.
///
/// Upstream predictor layout is `[a, s, (e), x]` over `16x16 = 256` visual
/// patches: `258` without extrinsics, `259` with extrinsics.
#[must_use]
pub const fn vjepa2_ac_tokens_per_unit(has_extrinsics: bool) -> u32 {
    if has_extrinsics {
        VJEPA2_AC_TOKENS_WITH_EXTRINSICS
    } else {
        VJEPA2_AC_TOKENS_NO_EXTRINSICS
    }
}

/// Declarative control-plane description of one model state component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateComponentSpec {
    /// Unique component name within the schema (control-plane metadata only).
    pub name: String,
    /// Semantic role of the component.
    pub kind: StateComponentKind,
    /// Element storage dtype (no implicit upcasts).
    pub dtype: DType,
    /// Prefix-invariance contract across steps and forks.
    pub prefix_invariance: PrefixInvariance,
    /// Physical fork/storage semantics.
    pub fork_semantics: ForkSemantics,
    /// Mutable per-branch byte footprint (0 allowed only for read-only shared components).
    pub bytes_per_branch: u64,
    /// Shared immutable prefix byte footprint (must be 0 when non-shareable).
    pub shared_prefix_bytes: u64,
    /// Logical token count per committed unit/frame, when token-indexed.
    pub logical_tokens_per_unit: Option<u32>,
    /// Physically padded token stride per unit/frame, when paged/padded.
    pub padded_tokens_per_unit: Option<u32>,
    /// Required byte alignment (non-zero power of two, >= `dtype.alignment()`).
    pub alignment: u32,
    /// True when written once at init and immutable thereafter (e.g., UND text KV).
    pub read_only_after_init: bool,
    /// Explicit assertion that `logical_tokens_per_unit` is exactly divisible by `page_tokens`.
    ///
    /// [`StateSchema::compile`] fails closed if this flag is `true` for an
    /// unaligned unit width such as V-JEPA 2-AC's 258 or 259 tokens at page size 16.
    pub exact_page_aligned: bool,
}

/// Control-plane state schema validated once at session init.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateSchema {
    /// Human-readable model/layout identifier.
    pub model_name: String,
    /// Default optimization layer targeted by this schema.
    pub layer: OptimizationLayer,
    /// Ordered component specifications; index becomes [`ComponentSlot`].
    pub components: Vec<StateComponentSpec>,
}

impl StateSchema {
    /// Creates a new uncompiled state schema.
    #[must_use]
    pub fn new(
        model_name: impl Into<String>,
        layer: OptimizationLayer,
        components: Vec<StateComponentSpec>,
    ) -> Self {
        Self {
            model_name: model_name.into(),
            layer,
            components,
        }
    }

    /// Returns a copy targeting a different [`OptimizationLayer`].
    #[must_use]
    pub fn with_layer(mut self, layer: OptimizationLayer) -> Self {
        self.layer = layer;
        self
    }

    /// Builds the RoboJEPA-22M schema (602 tokens/frame, padded KV stride 608 = 38 × 16).
    ///
    /// Uses 7 layers, 4 KV heads, head dim 128, 2 prefix frames, and 8 max frames
    /// matching the documented RoboJEPA-22M sizing baseline.
    pub fn robojepa_22m(dtype: DType) -> Result<Self, BranchError> {
        Self::robojepa_22m_with_dims(dtype, 7, 4, 128, 2, 8, 256)
    }

    /// Builds a parameterized RoboJEPA-22M schema with explicit KV dimensions.
    pub fn robojepa_22m_with_dims(
        dtype: DType,
        layers: u32,
        kv_heads: u32,
        head_dim: u32,
        prefix_frames: u32,
        max_frames: u32,
        pose_bytes_per_branch: u64,
    ) -> Result<Self, BranchError> {
        if max_frames < prefix_frames || prefix_frames == 0 {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "invalid RoboJEPA frame counts: prefix_frames={prefix_frames}, max_frames={max_frames}"
                ),
            });
        }
        let branch_frames = max_frames - prefix_frames;
        let bytes_per_frame = checked_kv_unit_bytes(
            layers,
            kv_heads,
            head_dim,
            ROBOJEPA_22M_PADDED_STRIDE,
            dtype,
        )?;
        let shared_prefix_bytes = checked_mul_u64(
            bytes_per_frame,
            u64::from(prefix_frames),
            "robojepa prefix kv",
        )?;
        let branch_kv_bytes = checked_mul_u64(
            bytes_per_frame,
            u64::from(branch_frames.max(1)),
            "robojepa branch kv",
        )?;

        Ok(Self::new(
            "robojepa-22m",
            OptimizationLayer::BranchedPlanning,
            vec![
                StateComponentSpec {
                    name: "kv_cache".to_string(),
                    kind: StateComponentKind::KvCache,
                    dtype,
                    prefix_invariance: PrefixInvariance::BlockCausalCommitted {
                        tokens_per_unit: ROBOJEPA_22M_TOKENS_PER_FRAME,
                    },
                    fork_semantics: ForkSemantics::SharePlusAppendPaged {
                        page_tokens: ROBOJEPA_22M_KV_PAGE_TOKENS,
                    },
                    bytes_per_branch: branch_kv_bytes,
                    shared_prefix_bytes,
                    logical_tokens_per_unit: Some(ROBOJEPA_22M_TOKENS_PER_FRAME),
                    padded_tokens_per_unit: Some(ROBOJEPA_22M_PADDED_STRIDE),
                    alignment: 128,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
                StateComponentSpec {
                    name: "pose_action_state".to_string(),
                    kind: StateComponentKind::PoseActionState,
                    dtype: DType::F32,
                    prefix_invariance: PrefixInvariance::NonShareable,
                    fork_semantics: ForkSemantics::DenseSnapshot {
                        bytes_per_branch: pose_bytes_per_branch,
                    },
                    bytes_per_branch: pose_bytes_per_branch,
                    shared_prefix_bytes: 0,
                    logical_tokens_per_unit: None,
                    padded_tokens_per_unit: None,
                    alignment: 16,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
            ],
        ))
    }

    /// Builds the V-JEPA 2-AC schema encoding the interleaved `[a, s, (e), x]` layout.
    ///
    /// With `16 * 16 = 256` visual patches, `tokens_per_unit` is **258** when
    /// `has_extrinsics == false` or **259** when `has_extrinsics == true` (never 256).
    /// Neither width is divisible by `page_tokens = 16`, so `exact_page_aligned` is
    /// strictly `false` and the padded KV stride is `272` (`17 * 16`).
    ///
    /// Note: default dimensions (`layers=12, kv_heads=16, head_dim=64`) are
    /// structural sizing defaults; pass measured checkpoint dims via
    /// [`Self::vjepa2_ac_with_dims`] for exact memory budgets.
    pub fn vjepa2_ac(dtype: DType, has_extrinsics: bool) -> Result<Self, BranchError> {
        Self::vjepa2_ac_with_dims(dtype, has_extrinsics, 12, 16, 64, 1, 4, 256)
    }

    /// Builds a parameterized V-JEPA 2-AC schema with explicit KV dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn vjepa2_ac_with_dims(
        dtype: DType,
        has_extrinsics: bool,
        layers: u32,
        kv_heads: u32,
        head_dim: u32,
        prefix_units: u32,
        max_units: u32,
        pose_bytes_per_branch: u64,
    ) -> Result<Self, BranchError> {
        if max_units < prefix_units || prefix_units == 0 {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "invalid V-JEPA 2-AC unit counts: prefix_units={prefix_units}, max_units={max_units}"
                ),
            });
        }
        let tokens_per_unit = vjepa2_ac_tokens_per_unit(has_extrinsics);
        let padded_tokens = next_aligned_tokens(tokens_per_unit, VJEPA2_AC_KV_PAGE_TOKENS)?;
        let bytes_per_unit =
            checked_kv_unit_bytes(layers, kv_heads, head_dim, padded_tokens, dtype)?;
        let branch_units = (max_units - prefix_units).max(1);
        let shared_prefix_bytes = checked_mul_u64(
            bytes_per_unit,
            u64::from(prefix_units),
            "vjepa2_ac prefix kv",
        )?;
        let branch_kv_bytes = checked_mul_u64(
            bytes_per_unit,
            u64::from(branch_units),
            "vjepa2_ac branch kv",
        )?;
        let name = if has_extrinsics {
            "vjepa2-ac-ext"
        } else {
            "vjepa2-ac"
        };

        Ok(Self::new(
            name,
            OptimizationLayer::BranchedPlanning,
            vec![
                StateComponentSpec {
                    name: "kv_cache".to_string(),
                    kind: StateComponentKind::KvCache,
                    dtype,
                    prefix_invariance: PrefixInvariance::BlockCausalCommitted { tokens_per_unit },
                    fork_semantics: ForkSemantics::SharePlusAppendPaged {
                        page_tokens: VJEPA2_AC_KV_PAGE_TOKENS,
                    },
                    bytes_per_branch: branch_kv_bytes,
                    shared_prefix_bytes,
                    logical_tokens_per_unit: Some(tokens_per_unit),
                    padded_tokens_per_unit: Some(padded_tokens),
                    alignment: 128,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
                StateComponentSpec {
                    name: "pose_action_state".to_string(),
                    kind: StateComponentKind::PoseActionState,
                    dtype: DType::F32,
                    prefix_invariance: PrefixInvariance::NonShareable,
                    fork_semantics: ForkSemantics::DenseSnapshot {
                        bytes_per_branch: pose_bytes_per_branch,
                    },
                    bytes_per_branch: pose_bytes_per_branch,
                    shared_prefix_bytes: 0,
                    logical_tokens_per_unit: None,
                    padded_tokens_per_unit: None,
                    alignment: 16,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
            ],
        ))
    }

    /// Builds the LeWorldModel PushT schema (`1 [CLS]` token/frame, `hist=3`,
    /// `DenseSnapshot` ring buffer of `3 * 192 * sizeof(dtype)` bytes).
    ///
    /// Defaults to [`OptimizationLayer::ModelAcceleration`] so Layer 1 works
    /// independently without requiring branching.
    pub fn lewm_pusht(dtype: DType) -> Result<Self, BranchError> {
        let latent_elems = u64::from(LEWM_PUSHT_HISTORY_SIZE)
            .checked_mul(u64::from(LEWM_PUSHT_LATENT_DIM))
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: "LeWM PushT latent element count overflow".to_string(),
            })?;
        let latent_bytes =
            dtype
                .checked_nbytes(latent_elems)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: "LeWM PushT latent byte size overflow".to_string(),
                })?;
        let action_bytes = checked_mul_u64(
            u64::from(LEWM_PUSHT_HISTORY_SIZE) * u64::from(LEWM_PUSHT_ACTION_DIM),
            DType::F32.byte_size() as u64,
            "lewm action ring",
        )?;

        Ok(Self::new(
            "lewm-pusht",
            OptimizationLayer::ModelAcceleration,
            vec![
                StateComponentSpec {
                    name: "latent_ring".to_string(),
                    kind: StateComponentKind::LatentRing,
                    dtype,
                    prefix_invariance: PrefixInvariance::NonShareable,
                    fork_semantics: ForkSemantics::DenseSnapshot {
                        bytes_per_branch: latent_bytes,
                    },
                    bytes_per_branch: latent_bytes,
                    shared_prefix_bytes: 0,
                    logical_tokens_per_unit: Some(LEWM_PUSHT_TOKENS_PER_FRAME),
                    padded_tokens_per_unit: Some(LEWM_PUSHT_TOKENS_PER_FRAME),
                    alignment: 16,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
                StateComponentSpec {
                    name: "action_ring".to_string(),
                    kind: StateComponentKind::PoseActionState,
                    dtype: DType::F32,
                    prefix_invariance: PrefixInvariance::NonShareable,
                    fork_semantics: ForkSemantics::DenseSnapshot {
                        bytes_per_branch: action_bytes,
                    },
                    bytes_per_branch: action_bytes,
                    shared_prefix_bytes: 0,
                    logical_tokens_per_unit: None,
                    padded_tokens_per_unit: None,
                    alignment: 16,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
            ],
        ))
    }

    /// Builds the Cosmos3-Nano / AR video diffusion schema capturing all six
    /// distinct state roles:
    /// - `und_text_kv`: encode-once immutable shared text conditioning KV
    /// - `gen_clean_kv`: committed clean generated-chunk KV (`BlockCausalCommitted`)
    /// - `active_noisy_chunk`: in-flight denoising scratch (`NonShareable`)
    /// - `rng_state`: Philox seed + counter offset
    /// - `scheduler_step`: current step index / sigma metadata
    /// - `vae_conv_state`: causal convolution state for `AutoencoderKLWan`
    ///
    /// Note: default byte sizes are structural sizing defaults; supply measured
    /// checkpoint sizes via [`Self::cosmos3_nano_with_sizes`] for admission budgets.
    pub fn cosmos3_nano(dtype: DType) -> Result<Self, BranchError> {
        let mib = 1024_u64 * 1024;
        Self::cosmos3_nano_with_sizes(dtype, 256, 16, 4 * mib, 32 * mib, 8 * mib, 2 * mib)
    }

    /// Builds a parameterized Cosmos3-Nano / AR video diffusion schema.
    pub fn cosmos3_nano_with_sizes(
        dtype: DType,
        chunk_tokens: u32,
        page_tokens: u32,
        und_text_kv_bytes: u64,
        gen_clean_kv_bytes_per_branch: u64,
        active_noisy_chunk_bytes: u64,
        vae_conv_state_bytes: u64,
    ) -> Result<Self, BranchError> {
        if chunk_tokens == 0 || page_tokens == 0 {
            return Err(BranchError::InvalidConfig {
                detail: "chunk_tokens and page_tokens must be greater than zero".to_string(),
            });
        }
        let padded_chunk = next_aligned_tokens(chunk_tokens, page_tokens)?;
        let exact_aligned = chunk_tokens.is_multiple_of(page_tokens);
        let und_prefix_bytes = if und_text_kv_bytes > 0 {
            und_text_kv_bytes
        } else {
            return Err(BranchError::InvalidConfig {
                detail: "und_text_kv_bytes must be greater than zero".to_string(),
            });
        };

        Ok(Self::new(
            "cosmos3-nano",
            OptimizationLayer::PersistentExecution,
            vec![
                StateComponentSpec {
                    name: "und_text_kv".to_string(),
                    kind: StateComponentKind::TextConditioningKv,
                    dtype,
                    prefix_invariance: PrefixInvariance::ExactCausal,
                    fork_semantics: ForkSemantics::SharePlusAppendPaged { page_tokens },
                    bytes_per_branch: 0,
                    shared_prefix_bytes: und_prefix_bytes,
                    logical_tokens_per_unit: None,
                    padded_tokens_per_unit: None,
                    alignment: 128,
                    read_only_after_init: true,
                    exact_page_aligned: false,
                },
                StateComponentSpec {
                    name: "gen_clean_kv".to_string(),
                    kind: StateComponentKind::KvCache,
                    dtype,
                    prefix_invariance: PrefixInvariance::BlockCausalCommitted {
                        tokens_per_unit: chunk_tokens,
                    },
                    fork_semantics: ForkSemantics::SharePlusAppendPaged { page_tokens },
                    bytes_per_branch: gen_clean_kv_bytes_per_branch,
                    shared_prefix_bytes: 0,
                    logical_tokens_per_unit: Some(chunk_tokens),
                    padded_tokens_per_unit: Some(padded_chunk),
                    alignment: 128,
                    read_only_after_init: false,
                    exact_page_aligned: exact_aligned,
                },
                StateComponentSpec {
                    name: "active_noisy_chunk".to_string(),
                    kind: StateComponentKind::ActiveNoisyChunk,
                    dtype,
                    prefix_invariance: PrefixInvariance::NonShareable,
                    fork_semantics: ForkSemantics::DenseSnapshot {
                        bytes_per_branch: active_noisy_chunk_bytes,
                    },
                    bytes_per_branch: active_noisy_chunk_bytes,
                    shared_prefix_bytes: 0,
                    logical_tokens_per_unit: Some(chunk_tokens),
                    padded_tokens_per_unit: Some(padded_chunk),
                    alignment: 128,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
                StateComponentSpec {
                    name: "rng_state".to_string(),
                    kind: StateComponentKind::RngState,
                    dtype: DType::U8,
                    prefix_invariance: PrefixInvariance::NonShareable,
                    fork_semantics: ForkSemantics::DenseSnapshot {
                        bytes_per_branch: 16,
                    },
                    bytes_per_branch: 16,
                    shared_prefix_bytes: 0,
                    logical_tokens_per_unit: None,
                    padded_tokens_per_unit: None,
                    alignment: 16,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
                StateComponentSpec {
                    name: "scheduler_step".to_string(),
                    kind: StateComponentKind::SchedulerStep,
                    dtype: DType::U8,
                    prefix_invariance: PrefixInvariance::NonShareable,
                    fork_semantics: ForkSemantics::DenseSnapshot {
                        bytes_per_branch: 16,
                    },
                    bytes_per_branch: 16,
                    shared_prefix_bytes: 0,
                    logical_tokens_per_unit: None,
                    padded_tokens_per_unit: None,
                    alignment: 16,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
                StateComponentSpec {
                    name: "vae_conv_state".to_string(),
                    kind: StateComponentKind::VaeConvState,
                    dtype,
                    prefix_invariance: PrefixInvariance::NonShareable,
                    fork_semantics: ForkSemantics::DenseSnapshot {
                        bytes_per_branch: vae_conv_state_bytes,
                    },
                    bytes_per_branch: vae_conv_state_bytes,
                    shared_prefix_bytes: 0,
                    logical_tokens_per_unit: None,
                    padded_tokens_per_unit: None,
                    alignment: 128,
                    read_only_after_init: false,
                    exact_page_aligned: false,
                },
            ],
        ))
    }

    /// Validates all schema invariants and lowers into a flat SoA [`CompiledStateLayout`].
    pub fn compile(&self) -> Result<CompiledStateLayout, BranchError> {
        if self.model_name.trim().is_empty() {
            return Err(BranchError::InvalidConfig {
                detail: "state schema model_name must not be empty".to_string(),
            });
        }
        if self.components.is_empty() {
            return Err(BranchError::InvalidConfig {
                detail: "state schema must declare at least one component".to_string(),
            });
        }
        if self.components.len() > usize::from(u16::MAX) {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "state schema has {} components, exceeding ComponentSlot(u16) limit {}",
                    self.components.len(),
                    u16::MAX
                ),
            });
        }

        let n = self.components.len();
        let mut seen_names = BTreeSet::new();

        let mut names = Vec::with_capacity(n);
        let mut kinds = Vec::with_capacity(n);
        let mut dtypes = Vec::with_capacity(n);
        let mut prefix_invariance = Vec::with_capacity(n);
        let mut fork_semantics = Vec::with_capacity(n);
        let mut branch_offsets = Vec::with_capacity(n);
        let mut branch_sizes = Vec::with_capacity(n);
        let mut prefix_offsets = Vec::with_capacity(n);
        let mut prefix_sizes = Vec::with_capacity(n);
        let mut alignments = Vec::with_capacity(n);
        let mut logical_tokens_per_unit = Vec::with_capacity(n);
        let mut padded_tokens_per_unit = Vec::with_capacity(n);
        let mut page_aligned = Vec::with_capacity(n);
        let mut read_only_after_init = Vec::with_capacity(n);

        let mut branch_cursor: u64 = 0;
        let mut prefix_cursor: u64 = 0;
        let mut max_alignment: u32 = 1;

        for comp in &self.components {
            let is_page_aligned = validate_component(comp, &mut seen_names)?;
            let align_u64 = u64::from(comp.alignment);
            max_alignment = max_alignment.max(comp.alignment);

            let branch_off = if comp.bytes_per_branch > 0 {
                let off = checked_align_up(branch_cursor, align_u64)?;
                branch_cursor = off.checked_add(comp.bytes_per_branch).ok_or_else(|| {
                    BranchError::InvalidConfig {
                        detail: format!(
                            "branch slab byte offset overflow at component {:?}",
                            comp.name
                        ),
                    }
                })?;
                off
            } else {
                0
            };

            let prefix_off = if comp.shared_prefix_bytes > 0 {
                let off = checked_align_up(prefix_cursor, align_u64)?;
                prefix_cursor = off.checked_add(comp.shared_prefix_bytes).ok_or_else(|| {
                    BranchError::InvalidConfig {
                        detail: format!(
                            "prefix slab byte offset overflow at component {:?}",
                            comp.name
                        ),
                    }
                })?;
                off
            } else {
                0
            };

            names.push(comp.name.clone());
            kinds.push(comp.kind);
            dtypes.push(comp.dtype);
            prefix_invariance.push(comp.prefix_invariance);
            fork_semantics.push(comp.fork_semantics);
            branch_offsets.push(branch_off);
            branch_sizes.push(comp.bytes_per_branch);
            prefix_offsets.push(prefix_off);
            prefix_sizes.push(comp.shared_prefix_bytes);
            alignments.push(comp.alignment);
            logical_tokens_per_unit.push(comp.logical_tokens_per_unit);
            padded_tokens_per_unit.push(comp.padded_tokens_per_unit);
            page_aligned.push(is_page_aligned);
            read_only_after_init.push(comp.read_only_after_init);
        }

        let max_align_u64 = u64::from(max_alignment);
        let branch_stride_bytes = if branch_cursor > 0 {
            checked_align_up(branch_cursor, max_align_u64)?
        } else {
            0
        };
        let shared_prefix_bytes = if prefix_cursor > 0 {
            checked_align_up(prefix_cursor, max_align_u64)?
        } else {
            0
        };

        Ok(CompiledStateLayout {
            model_name: self.model_name.clone(),
            layer: self.layer,
            names,
            kinds,
            dtypes,
            prefix_invariance,
            fork_semantics,
            branch_offsets,
            branch_sizes,
            prefix_offsets,
            prefix_sizes,
            alignments,
            logical_tokens_per_unit,
            padded_tokens_per_unit,
            page_aligned,
            read_only_after_init,
            branch_stride_bytes,
            shared_prefix_bytes,
            max_alignment,
        })
    }
}

/// Immutable flat structure-of-arrays (SoA) data-plane layout compiled from [`StateSchema`].
///
/// Hot-path callers address entries by [`ComponentSlot`] and [`BranchSlot`]
/// with O(1) indexed access and zero `Vec<StateComponent>` allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledStateLayout {
    model_name: String,
    layer: OptimizationLayer,
    names: Vec<String>,
    kinds: Vec<StateComponentKind>,
    dtypes: Vec<DType>,
    prefix_invariance: Vec<PrefixInvariance>,
    fork_semantics: Vec<ForkSemantics>,
    branch_offsets: Vec<u64>,
    branch_sizes: Vec<u64>,
    prefix_offsets: Vec<u64>,
    prefix_sizes: Vec<u64>,
    alignments: Vec<u32>,
    logical_tokens_per_unit: Vec<Option<u32>>,
    padded_tokens_per_unit: Vec<Option<u32>>,
    page_aligned: Vec<bool>,
    read_only_after_init: Vec<bool>,
    branch_stride_bytes: u64,
    shared_prefix_bytes: u64,
    max_alignment: u32,
}

impl CompiledStateLayout {
    /// Model/layout identifier.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Target optimization layer.
    #[must_use]
    pub const fn layer(&self) -> OptimizationLayer {
        self.layer
    }

    /// Returns `true` only when this layout requires Layer 3 branching.
    #[must_use]
    pub const fn requires_branching(&self) -> bool {
        self.layer.requires_branching()
    }

    /// Number of compiled state component slots.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.kinds.len()
    }

    /// Aligned stride between consecutive branch slabs in bytes.
    #[must_use]
    pub const fn branch_stride_bytes(&self) -> u64 {
        self.branch_stride_bytes
    }

    /// Aligned total size of the immutable shared prefix slab in bytes.
    #[must_use]
    pub const fn shared_prefix_bytes(&self) -> u64 {
        self.shared_prefix_bytes
    }

    /// Maximum component alignment across the compiled layout.
    #[must_use]
    pub const fn max_alignment(&self) -> u32 {
        self.max_alignment
    }

    /// Returns `true` when at least one component has a shareable prefix.
    #[must_use]
    pub fn has_shareable_prefix(&self) -> bool {
        self.prefix_invariance.iter().any(|p| p.is_shareable())
            && self.fork_semantics.iter().any(|f| f.shares_prefix())
    }

    /// Control-plane helper resolving a component name to its compact [`ComponentSlot`].
    #[must_use]
    pub fn find_slot(&self, name: &str) -> Option<ComponentSlot> {
        let idx = self.names.iter().position(|n| n == name)?;
        u16::try_from(idx).ok().map(ComponentSlot::new)
    }

    /// Converts a `u64` [`BranchId`] into a compact [`BranchSlot`].
    pub fn checked_branch_slot(id: BranchId) -> Result<BranchSlot, BranchError> {
        BranchSlot::try_from_branch_id(id)
    }

    /// Component name for diagnostics (control plane).
    #[must_use]
    pub fn name(&self, slot: ComponentSlot) -> Option<&str> {
        self.names.get(slot.as_index()).map(String::as_str)
    }

    /// Component kind for `slot`.
    #[must_use]
    pub fn kind(&self, slot: ComponentSlot) -> Option<StateComponentKind> {
        self.kinds.get(slot.as_index()).copied()
    }

    /// Component element dtype for `slot`.
    #[must_use]
    pub fn dtype(&self, slot: ComponentSlot) -> Option<DType> {
        self.dtypes.get(slot.as_index()).copied()
    }

    /// Prefix-invariance contract for `slot`.
    #[must_use]
    pub fn prefix_invariance(&self, slot: ComponentSlot) -> Option<PrefixInvariance> {
        self.prefix_invariance.get(slot.as_index()).copied()
    }

    /// Physical fork semantics for `slot`.
    #[must_use]
    pub fn fork_semantics(&self, slot: ComponentSlot) -> Option<ForkSemantics> {
        self.fork_semantics.get(slot.as_index()).copied()
    }

    /// Byte alignment for `slot`.
    #[must_use]
    pub fn alignment(&self, slot: ComponentSlot) -> Option<u32> {
        self.alignments.get(slot.as_index()).copied()
    }

    /// Byte offset inside one branch slab for `slot`.
    #[must_use]
    pub fn branch_offset(&self, slot: ComponentSlot) -> Option<u64> {
        self.branch_offsets.get(slot.as_index()).copied()
    }

    /// Mutable per-branch byte footprint for `slot`.
    #[must_use]
    pub fn branch_size(&self, slot: ComponentSlot) -> Option<u64> {
        self.branch_sizes.get(slot.as_index()).copied()
    }

    /// Byte offset inside the shared immutable prefix slab for `slot`.
    #[must_use]
    pub fn prefix_offset(&self, slot: ComponentSlot) -> Option<u64> {
        self.prefix_offsets.get(slot.as_index()).copied()
    }

    /// Shared immutable prefix byte footprint for `slot`.
    #[must_use]
    pub fn prefix_size(&self, slot: ComponentSlot) -> Option<u64> {
        self.prefix_sizes.get(slot.as_index()).copied()
    }

    /// Logical token count per unit for `slot`, when token-indexed.
    #[must_use]
    pub fn logical_tokens(&self, slot: ComponentSlot) -> Option<u32> {
        self.logical_tokens_per_unit
            .get(slot.as_index())
            .copied()
            .flatten()
    }

    /// Padded token stride per unit for `slot`, when paged/padded.
    #[must_use]
    pub fn padded_tokens(&self, slot: ComponentSlot) -> Option<u32> {
        self.padded_tokens_per_unit
            .get(slot.as_index())
            .copied()
            .flatten()
    }

    /// Computed page-alignment truth (`logical_tokens % page_tokens == 0`).
    #[must_use]
    pub fn is_page_aligned(&self, slot: ComponentSlot) -> Option<bool> {
        self.page_aligned.get(slot.as_index()).copied()
    }

    /// Whether `slot` is encode-once read-only after initialization.
    #[must_use]
    pub fn is_read_only_after_init(&self, slot: ComponentSlot) -> Option<bool> {
        self.read_only_after_init.get(slot.as_index()).copied()
    }

    /// O(1) data-plane byte offset for `(slot, branch)` inside a contiguous branch arena.
    ///
    /// Returns `None` if `slot` is out of bounds, the component has zero per-branch
    /// mutable bytes (e.g., read-only shared prefix), or byte arithmetic overflows.
    #[must_use]
    pub fn component_offset_for_branch(
        &self,
        slot: ComponentSlot,
        branch: BranchSlot,
    ) -> Option<u64> {
        let size = *self.branch_sizes.get(slot.as_index())?;
        if size == 0 {
            return None;
        }
        let inner_off = *self.branch_offsets.get(slot.as_index())?;
        branch
            .as_u64()
            .checked_mul(self.branch_stride_bytes)?
            .checked_add(inner_off)
    }

    /// Computes total mutable branch arena bytes for `num_branches` with overflow checking.
    pub fn total_branch_slab_bytes(&self, num_branches: u32) -> Result<u64, BranchError> {
        self.branch_stride_bytes
            .checked_mul(u64::from(num_branches))
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: format!(
                    "branch slab size overflow: stride={} * num_branches={num_branches}",
                    self.branch_stride_bytes
                ),
            })
    }

    /// Computes total state bytes (`shared_prefix_bytes + num_branches * branch_stride_bytes`).
    pub fn total_bytes(&self, num_branches: u32) -> Result<u64, BranchError> {
        let mutable = self.total_branch_slab_bytes(num_branches)?;
        self.shared_prefix_bytes
            .checked_add(mutable)
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: "total state byte size overflow".to_string(),
            })
    }

    /// Projects this compiled layout into [`MemoryBuckets`] for [`crate::ledger::MemoryLedger`] admission.
    pub fn to_memory_buckets(
        &self,
        num_branches: u32,
        weights_bytes: u64,
        transient_workspace_bytes: u64,
        host_pinned_staging_bytes: u64,
    ) -> Result<MemoryBuckets, BranchError> {
        let cow_mutable_bytes = self.total_branch_slab_bytes(num_branches)?;
        Ok(MemoryBuckets {
            weights_bytes,
            immutable_prefix_bytes: self.shared_prefix_bytes,
            cow_mutable_bytes,
            transient_workspace_bytes,
            host_pinned_staging_bytes,
        })
    }
}

fn validate_component<'a>(
    comp: &'a StateComponentSpec,
    seen_names: &mut BTreeSet<&'a str>,
) -> Result<bool, BranchError> {
    if comp.name.trim().is_empty() {
        return Err(BranchError::InvalidConfig {
            detail: "state component name must not be empty".to_string(),
        });
    }
    if !seen_names.insert(comp.name.as_str()) {
        return Err(BranchError::InvalidConfig {
            detail: format!("duplicate state component name {:?}", comp.name),
        });
    }

    if comp.alignment == 0 || !comp.alignment.is_power_of_two() {
        return Err(BranchError::InvalidConfig {
            detail: format!(
                "component {:?} alignment ({}) must be a non-zero power of two",
                comp.name, comp.alignment
            ),
        });
    }
    let min_align = comp.dtype.alignment() as u32;
    if comp.alignment < min_align {
        return Err(BranchError::InvalidConfig {
            detail: format!(
                "component {:?} alignment ({}) is smaller than {} element alignment ({min_align})",
                comp.name, comp.alignment, comp.dtype
            ),
        });
    }

    if comp.kind.forbids_prefix_share() {
        if comp.prefix_invariance.is_shareable() {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "component {:?} ({}) forbids prefix sharing mid-chunk; must be NonShareable",
                    comp.name,
                    comp.kind.as_str()
                ),
            });
        }
        if comp.fork_semantics.shares_prefix() {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "component {:?} ({}) cannot use {} mid-chunk",
                    comp.name,
                    comp.kind.as_str(),
                    comp.fork_semantics.as_str()
                ),
            });
        }
        if comp.read_only_after_init {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "component {:?} ({}) is mutable scratch and cannot be read_only_after_init",
                    comp.name,
                    comp.kind.as_str()
                ),
            });
        }
    }

    if comp.prefix_invariance == PrefixInvariance::NonShareable {
        if comp.fork_semantics.shares_prefix() {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "component {:?} is NonShareable and cannot use {}",
                    comp.name,
                    comp.fork_semantics.as_str()
                ),
            });
        }
        if comp.shared_prefix_bytes > 0 {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "component {:?} is NonShareable and must have shared_prefix_bytes == 0",
                    comp.name
                ),
            });
        }
        if comp.read_only_after_init {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "component {:?} cannot be both NonShareable and read_only_after_init",
                    comp.name
                ),
            });
        }
    }

    if comp.kind == StateComponentKind::TextConditioningKv && !comp.read_only_after_init {
        return Err(BranchError::InvalidConfig {
            detail: format!(
                "component {:?} (text_conditioning_kv) must be marked read_only_after_init",
                comp.name
            ),
        });
    }

    if comp.bytes_per_branch == 0 && !(comp.read_only_after_init && comp.shared_prefix_bytes > 0) {
        return Err(BranchError::InvalidConfig {
            detail: format!(
                "component {:?} must have bytes_per_branch > 0 (or be read_only_after_init with shared_prefix_bytes > 0)",
                comp.name
            ),
        });
    }

    if let PrefixInvariance::BlockCausalCommitted { tokens_per_unit } = comp.prefix_invariance {
        if tokens_per_unit == 0 {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "component {:?} BlockCausalCommitted tokens_per_unit must be > 0",
                    comp.name
                ),
            });
        }
        if let Some(logical) = comp.logical_tokens_per_unit {
            if logical != tokens_per_unit {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "component {:?} logical_tokens_per_unit ({logical}) != BlockCausalCommitted ({tokens_per_unit})",
                        comp.name
                    ),
                });
            }
        }
    }

    let is_page_aligned = match comp.fork_semantics {
        ForkSemantics::SharePlusAppendPaged { page_tokens } => {
            if page_tokens == 0 {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "component {:?} SharePlusAppendPaged page_tokens must be > 0",
                        comp.name
                    ),
                });
            }
            let unit_tokens = comp
                .logical_tokens_per_unit
                .or_else(|| comp.prefix_invariance.tokens_per_unit());
            let aligned = unit_tokens
                .map(|t| t > 0 && t % page_tokens == 0)
                .unwrap_or(false);
            if comp.exact_page_aligned && !aligned {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "component {:?} falsely claimed exact_page_aligned for unit_tokens={unit_tokens:?}, page_tokens={page_tokens}",
                        comp.name
                    ),
                });
            }
            if let Some(padded) = comp.padded_tokens_per_unit {
                if let Some(logical) = unit_tokens {
                    if padded < logical {
                        return Err(BranchError::InvalidConfig {
                            detail: format!(
                                "component {:?} padded_tokens_per_unit ({padded}) < logical ({logical})",
                                comp.name
                            ),
                        });
                    }
                }
                if padded % page_tokens != 0 {
                    return Err(BranchError::InvalidConfig {
                        detail: format!(
                            "component {:?} padded_tokens_per_unit ({padded}) is not divisible by page_tokens ({page_tokens})",
                            comp.name
                        ),
                    });
                }
            } else if let Some(logical) = unit_tokens {
                if !aligned {
                    return Err(BranchError::InvalidConfig {
                        detail: format!(
                            "component {:?} logical_tokens_per_unit ({logical}) is not divisible by page_tokens ({page_tokens}); explicit padded_tokens_per_unit is required",
                            comp.name
                        ),
                    });
                }
            }
            aligned
        }
        ForkSemantics::RollingWindowIndirection { window_units } => {
            if window_units == 0 {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "component {:?} RollingWindowIndirection window_units must be > 0",
                        comp.name
                    ),
                });
            }
            if comp.exact_page_aligned {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "component {:?} cannot claim exact_page_aligned with rolling_window_indirection",
                        comp.name
                    ),
                });
            }
            false
        }
        ForkSemantics::DenseSnapshot { bytes_per_branch } => {
            if bytes_per_branch != comp.bytes_per_branch {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "component {:?} DenseSnapshot bytes_per_branch ({bytes_per_branch}) != component bytes_per_branch ({})",
                        comp.name, comp.bytes_per_branch
                    ),
                });
            }
            if comp.exact_page_aligned {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "component {:?} cannot claim exact_page_aligned with dense_snapshot",
                        comp.name
                    ),
                });
            }
            false
        }
    };

    Ok(is_page_aligned)
}

fn checked_mul_u64(a: u64, b: u64, label: &str) -> Result<u64, BranchError> {
    a.checked_mul(b).ok_or_else(|| BranchError::InvalidConfig {
        detail: format!("byte size overflow computing {label}"),
    })
}

fn checked_kv_unit_bytes(
    layers: u32,
    kv_heads: u32,
    head_dim: u32,
    padded_tokens: u32,
    dtype: DType,
) -> Result<u64, BranchError> {
    // 2 tensors (K and V) per layer
    let elems = 2_u64
        .checked_mul(u64::from(layers))
        .and_then(|v| v.checked_mul(u64::from(kv_heads)))
        .and_then(|v| v.checked_mul(u64::from(padded_tokens)))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or_else(|| BranchError::InvalidConfig {
            detail: "KV element count overflow".to_string(),
        })?;
    dtype
        .checked_nbytes(elems)
        .ok_or_else(|| BranchError::InvalidConfig {
            detail: "KV byte size overflow".to_string(),
        })
}
