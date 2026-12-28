//! Contract tests for the control-plane/data-plane State IR and target model schemas.

use branchrt_core::{
    checked_align_up, next_aligned_tokens, vjepa2_ac_tokens_per_unit, BranchId, BranchSlot,
    ComponentSlot, DType, DeviceArch, ErrorCode, ForkSemantics, MemoryLedger, MemoryLedgerConfig,
    OptimizationLayer, PrefixInvariance, StateComponentKind, StateComponentSpec, StateSchema,
    LEWM_PUSHT_HISTORY_SIZE, LEWM_PUSHT_LATENT_DIM, LEWM_PUSHT_TOKENS_PER_FRAME,
    ROBOJEPA_22M_KV_PAGE_TOKENS, ROBOJEPA_22M_PADDED_STRIDE, ROBOJEPA_22M_TOKENS_PER_FRAME,
    VJEPA2_AC_KV_PAGE_TOKENS, VJEPA2_AC_TOKENS_NO_EXTRINSICS, VJEPA2_AC_TOKENS_WITH_EXTRINSICS,
    VJEPA2_AC_VISUAL_PATCHES,
};

#[test]
fn policy_enums_expose_canonical_labels_and_semantics() {
    assert!(PrefixInvariance::ExactCausal.is_shareable());
    assert!(PrefixInvariance::BlockCausalCommitted {
        tokens_per_unit: 602
    }
    .is_shareable());
    assert!(!PrefixInvariance::NonShareable.is_shareable());
    assert_eq!(
        PrefixInvariance::BlockCausalCommitted {
            tokens_per_unit: 259
        }
        .tokens_per_unit(),
        Some(259)
    );
    assert_eq!(PrefixInvariance::ExactCausal.as_str(), "exact_causal");
    assert_eq!(
        PrefixInvariance::BlockCausalCommitted {
            tokens_per_unit: 602
        }
        .as_str(),
        "block_causal_committed"
    );
    assert_eq!(PrefixInvariance::NonShareable.as_str(), "non_shareable");

    assert!(ForkSemantics::SharePlusAppendPaged { page_tokens: 16 }.shares_prefix());
    assert_eq!(
        ForkSemantics::SharePlusAppendPaged { page_tokens: 16 }.page_tokens(),
        Some(16)
    );
    assert!(!ForkSemantics::RollingWindowIndirection { window_units: 3 }.shares_prefix());
    assert!(!ForkSemantics::DenseSnapshot {
        bytes_per_branch: 128
    }
    .shares_prefix());

    assert!(!OptimizationLayer::ModelAcceleration.requires_branching());
    assert!(!OptimizationLayer::PersistentExecution.requires_branching());
    assert!(OptimizationLayer::BranchedPlanning.requires_branching());
    assert_eq!(
        OptimizationLayer::ModelAcceleration.as_str(),
        "model_acceleration"
    );
    assert_eq!(
        OptimizationLayer::PersistentExecution.as_str(),
        "persistent_execution"
    );
    assert_eq!(
        OptimizationLayer::BranchedPlanning.as_str(),
        "branched_planning"
    );

    assert!(StateComponentKind::ActiveNoisyChunk.forbids_prefix_share());
    assert!(!StateComponentKind::KvCache.forbids_prefix_share());
    assert!(!StateComponentKind::TextConditioningKv.forbids_prefix_share());
    assert_eq!(StateComponentKind::VaeConvState.as_str(), "vae_conv_state");
}

#[test]
fn alignment_and_compact_slot_helpers() {
    assert_eq!(checked_align_up(0, 128).unwrap(), 0);
    assert_eq!(checked_align_up(1, 128).unwrap(), 128);
    assert_eq!(checked_align_up(128, 128).unwrap(), 128);
    assert_eq!(checked_align_up(129, 128).unwrap(), 256);
    assert_eq!(
        checked_align_up(64, 12).unwrap_err().code(),
        ErrorCode::InvalidConfig
    );
    assert_eq!(
        checked_align_up(u64::MAX, 16).unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    assert_eq!(next_aligned_tokens(602, 16).unwrap(), 608);
    assert_eq!(next_aligned_tokens(258, 16).unwrap(), 272);
    assert_eq!(next_aligned_tokens(259, 16).unwrap(), 272);
    assert_eq!(next_aligned_tokens(256, 16).unwrap(), 256);
    assert_eq!(
        next_aligned_tokens(602, 0).unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    let slot = ComponentSlot::new(3);
    assert_eq!(slot.get(), 3);
    assert_eq!(slot.as_index(), 3);
    assert_eq!(slot.to_string(), "slot-3");

    let bslot = BranchSlot::try_from_branch_id(BranchId::new(7)).unwrap();
    assert_eq!(bslot.get(), 7);
    assert_eq!(bslot.to_string(), "bslot-7");
    assert_eq!(
        BranchSlot::try_from_branch_id(BranchId::new(u64::from(u32::MAX) + 1))
            .unwrap_err()
            .code(),
        ErrorCode::InvalidConfig
    );
}

#[test]
fn robojepa_22m_schema_contract_and_soa_offsets() {
    assert_eq!(ROBOJEPA_22M_TOKENS_PER_FRAME, 602);
    assert_eq!(ROBOJEPA_22M_PADDED_STRIDE, 38 * 16);
    assert_ne!(
        ROBOJEPA_22M_TOKENS_PER_FRAME % ROBOJEPA_22M_KV_PAGE_TOKENS,
        0
    );
    assert_eq!(ROBOJEPA_22M_PADDED_STRIDE % ROBOJEPA_22M_KV_PAGE_TOKENS, 0);

    let schema = StateSchema::robojepa_22m(DType::F16).unwrap();
    let layout = schema.compile().unwrap();
    assert_eq!(layout.model_name(), "robojepa-22m");
    assert_eq!(layout.layer(), OptimizationLayer::BranchedPlanning);
    assert!(layout.requires_branching());
    assert!(layout.has_shareable_prefix());
    assert_eq!(layout.slot_count(), 2);

    let kv_slot = layout.find_slot("kv_cache").unwrap();
    let pose_slot = layout.find_slot("pose_action_state").unwrap();
    assert_eq!(layout.kind(kv_slot), Some(StateComponentKind::KvCache));
    assert_eq!(layout.logical_tokens(kv_slot), Some(602));
    assert_eq!(layout.padded_tokens(kv_slot), Some(608));
    assert_eq!(layout.is_page_aligned(kv_slot), Some(false));
    assert_eq!(
        layout.prefix_invariance(kv_slot),
        Some(PrefixInvariance::BlockCausalCommitted {
            tokens_per_unit: 602
        })
    );
    assert_eq!(
        layout.fork_semantics(kv_slot),
        Some(ForkSemantics::SharePlusAppendPaged { page_tokens: 16 })
    );

    assert_eq!(
        layout.kind(pose_slot),
        Some(StateComponentKind::PoseActionState)
    );
    assert_eq!(
        layout.prefix_invariance(pose_slot),
        Some(PrefixInvariance::NonShareable)
    );

    // Data-plane O(1) offset addressing by (ComponentSlot, BranchSlot).
    let b0_kv = layout
        .component_offset_for_branch(kv_slot, BranchSlot::new(0))
        .unwrap();
    let b3_kv = layout
        .component_offset_for_branch(kv_slot, BranchSlot::new(3))
        .unwrap();
    assert_eq!(b0_kv, 0);
    assert_eq!(b3_kv, 3 * layout.branch_stride_bytes());
    assert_eq!(b3_kv % 128, 0);

    let b2_pose = layout
        .component_offset_for_branch(pose_slot, BranchSlot::new(2))
        .unwrap();
    assert_eq!(
        b2_pose,
        2 * layout.branch_stride_bytes() + layout.branch_offset(pose_slot).unwrap()
    );
    assert_eq!(b2_pose % 16, 0);

    // Verify ledger integration.
    let buckets = layout
        .to_memory_buckets(16, 128 * 1024 * 1024, 0, 0)
        .unwrap();
    assert_eq!(buckets.immutable_prefix_bytes, layout.shared_prefix_bytes());
    assert_eq!(
        buckets.cow_mutable_bytes,
        layout.total_branch_slab_bytes(16).unwrap()
    );
    let ledger = MemoryLedger::new(
        MemoryLedgerConfig::new(
            DeviceArch::Gb10Sm121,
            16 * 1024 * 1024 * 1024,
            1024 * 1024 * 1024,
            None,
        )
        .unwrap(),
    );
    assert!(ledger.check_admission(&buckets, None, Some(16)).is_ok());
}

#[test]
fn vjepa2_ac_token_interleaving_258_and_259_not_page_aligned() {
    assert_eq!(VJEPA2_AC_VISUAL_PATCHES, 16 * 16);
    assert_eq!(VJEPA2_AC_TOKENS_NO_EXTRINSICS, 258);
    assert_eq!(VJEPA2_AC_TOKENS_WITH_EXTRINSICS, 259);
    assert_eq!(vjepa2_ac_tokens_per_unit(false), 258);
    assert_eq!(vjepa2_ac_tokens_per_unit(true), 259);
    assert_ne!(258 % VJEPA2_AC_KV_PAGE_TOKENS, 0);
    assert_ne!(259 % VJEPA2_AC_KV_PAGE_TOKENS, 0);

    for (has_ext, expected_tok) in [(false, 258_u32), (true, 259_u32)] {
        let schema = StateSchema::vjepa2_ac(DType::Bf16, has_ext).unwrap();
        let layout = schema.compile().unwrap();
        let kv = layout.find_slot("kv_cache").unwrap();
        assert_eq!(layout.logical_tokens(kv), Some(expected_tok));
        assert_eq!(layout.padded_tokens(kv), Some(272));
        assert_eq!(layout.is_page_aligned(kv), Some(false));
        assert_eq!(
            layout.prefix_invariance(kv),
            Some(PrefixInvariance::BlockCausalCommitted {
                tokens_per_unit: expected_tok
            })
        );

        // Attempting to falsely claim exact 16-token page alignment MUST fail closed.
        let mut forged = schema.clone();
        forged.components[0].exact_page_aligned = true;
        let err = forged.compile().unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidConfig);
        assert!(err.to_string().contains("exact_page_aligned"));
    }

    // Missing padded stride when logical tokens are not page-aligned MUST fail closed.
    let mut unpadded = StateSchema::vjepa2_ac(DType::Bf16, true).unwrap();
    unpadded.components[0].padded_tokens_per_unit = None;
    assert_eq!(
        unpadded.compile().unwrap_err().code(),
        ErrorCode::InvalidConfig
    );
}

#[test]
fn lewm_pusht_model_acceleration_independent_of_branching() {
    let schema = StateSchema::lewm_pusht(DType::F16).unwrap();
    let layout = schema.compile().unwrap();

    assert_eq!(layout.model_name(), "lewm-pusht");
    assert_eq!(layout.layer(), OptimizationLayer::ModelAcceleration);
    assert!(!layout.requires_branching());
    assert!(!layout.has_shareable_prefix());
    assert_eq!(layout.shared_prefix_bytes(), 0);

    let ring = layout.find_slot("latent_ring").unwrap();
    assert_eq!(layout.kind(ring), Some(StateComponentKind::LatentRing));
    assert_eq!(
        layout.logical_tokens(ring),
        Some(LEWM_PUSHT_TOKENS_PER_FRAME)
    );
    let expected_bytes = u64::from(LEWM_PUSHT_HISTORY_SIZE)
        * u64::from(LEWM_PUSHT_LATENT_DIM)
        * DType::F16.byte_size() as u64;
    assert_eq!(expected_bytes, 3 * 192 * 2);
    assert_eq!(layout.branch_size(ring), Some(expected_bytes));
    assert_eq!(
        layout.fork_semantics(ring),
        Some(ForkSemantics::DenseSnapshot {
            bytes_per_branch: expected_bytes
        })
    );

    // FP32 scaling double-check.
    let f32_layout = StateSchema::lewm_pusht(DType::F32)
        .unwrap()
        .compile()
        .unwrap();
    let f32_ring = f32_layout.find_slot("latent_ring").unwrap();
    assert_eq!(f32_layout.branch_size(f32_ring), Some(3 * 192 * 4));
}

#[test]
fn cosmos3_nano_schema_and_fail_closed_invariants() {
    let schema = StateSchema::cosmos3_nano(DType::Bf16).unwrap();
    let layout = schema.compile().unwrap();

    assert_eq!(layout.model_name(), "cosmos3-nano");
    assert_eq!(layout.layer(), OptimizationLayer::PersistentExecution);
    assert!(!layout.requires_branching());
    assert!(layout.has_shareable_prefix());
    assert_eq!(layout.slot_count(), 6);

    let und = layout.find_slot("und_text_kv").unwrap();
    assert_eq!(
        layout.kind(und),
        Some(StateComponentKind::TextConditioningKv)
    );
    assert_eq!(layout.is_read_only_after_init(und), Some(true));
    assert_eq!(
        layout.prefix_invariance(und),
        Some(PrefixInvariance::ExactCausal)
    );
    assert_eq!(layout.branch_size(und), Some(0));
    assert!(layout.prefix_size(und).unwrap() > 0);
    // Read-only shared prefix has no mutable per-branch offset.
    assert_eq!(
        layout.component_offset_for_branch(und, BranchSlot::new(0)),
        None
    );

    let gen_kv = layout.find_slot("gen_clean_kv").unwrap();
    assert_eq!(layout.kind(gen_kv), Some(StateComponentKind::KvCache));
    assert!(matches!(
        layout.prefix_invariance(gen_kv),
        Some(PrefixInvariance::BlockCausalCommitted { .. })
    ));

    let noisy = layout.find_slot("active_noisy_chunk").unwrap();
    assert_eq!(
        layout.kind(noisy),
        Some(StateComponentKind::ActiveNoisyChunk)
    );
    assert_eq!(
        layout.prefix_invariance(noisy),
        Some(PrefixInvariance::NonShareable)
    );
    assert_eq!(layout.is_read_only_after_init(noisy), Some(false));

    let rng = layout.find_slot("rng_state").unwrap();
    assert_eq!(layout.kind(rng), Some(StateComponentKind::RngState));
    assert_eq!(layout.branch_size(rng), Some(16));

    let step = layout.find_slot("scheduler_step").unwrap();
    assert_eq!(layout.kind(step), Some(StateComponentKind::SchedulerStep));
    assert_eq!(layout.branch_size(step), Some(16));

    let vae = layout.find_slot("vae_conv_state").unwrap();
    assert_eq!(layout.kind(vae), Some(StateComponentKind::VaeConvState));
    assert!(layout.branch_size(vae).unwrap() > 0);

    // Fail-closed 1: ActiveNoisyChunk marked SharePlusAppendPaged mid-chunk.
    let mut bad_paged_noisy = schema.clone();
    bad_paged_noisy.components[2].fork_semantics =
        ForkSemantics::SharePlusAppendPaged { page_tokens: 16 };
    assert_eq!(
        bad_paged_noisy.compile().unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    // Fail-closed 2: ActiveNoisyChunk marked BlockCausalCommitted mid-chunk.
    let mut bad_causal_noisy = schema.clone();
    bad_causal_noisy.components[2].prefix_invariance = PrefixInvariance::BlockCausalCommitted {
        tokens_per_unit: 256,
    };
    assert_eq!(
        bad_causal_noisy.compile().unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    // Fail-closed 3: NonShareable component marked SharePlusAppendPaged.
    let mut bad_nonshare_paged = schema.clone();
    bad_nonshare_paged.components[3].fork_semantics =
        ForkSemantics::SharePlusAppendPaged { page_tokens: 16 };
    assert_eq!(
        bad_nonshare_paged.compile().unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    // Fail-closed 4: NonShareable component claiming shared_prefix_bytes > 0.
    let mut bad_nonshare_prefix = schema.clone();
    bad_nonshare_prefix.components[4].shared_prefix_bytes = 64;
    assert_eq!(
        bad_nonshare_prefix.compile().unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    // Fail-closed 5: TextConditioningKv marked mutable.
    let mut bad_und = schema.clone();
    bad_und.components[0].read_only_after_init = false;
    assert_eq!(
        bad_und.compile().unwrap_err().code(),
        ErrorCode::InvalidConfig
    );
}

#[test]
fn overflow_and_duplicate_component_validation_fail_closed() {
    let dup = StateSchema::new(
        "dup-test",
        OptimizationLayer::ModelAcceleration,
        vec![
            StateComponentSpec {
                name: "x".to_string(),
                kind: StateComponentKind::Custom,
                dtype: DType::F32,
                prefix_invariance: PrefixInvariance::NonShareable,
                fork_semantics: ForkSemantics::DenseSnapshot {
                    bytes_per_branch: 64,
                },
                bytes_per_branch: 64,
                shared_prefix_bytes: 0,
                logical_tokens_per_unit: None,
                padded_tokens_per_unit: None,
                alignment: 16,
                read_only_after_init: false,
                exact_page_aligned: false,
            },
            StateComponentSpec {
                name: "x".to_string(),
                kind: StateComponentKind::Custom,
                dtype: DType::F32,
                prefix_invariance: PrefixInvariance::NonShareable,
                fork_semantics: ForkSemantics::DenseSnapshot {
                    bytes_per_branch: 64,
                },
                bytes_per_branch: 64,
                shared_prefix_bytes: 0,
                logical_tokens_per_unit: None,
                padded_tokens_per_unit: None,
                alignment: 16,
                read_only_after_init: false,
                exact_page_aligned: false,
            },
        ],
    );
    assert_eq!(dup.compile().unwrap_err().code(), ErrorCode::InvalidConfig);

    // Alignment smaller than element alignment must fail closed.
    let unaligned = StateSchema::new(
        "align-test",
        OptimizationLayer::ModelAcceleration,
        vec![StateComponentSpec {
            name: "f64_buf".to_string(),
            kind: StateComponentKind::Custom,
            dtype: DType::F64,
            prefix_invariance: PrefixInvariance::NonShareable,
            fork_semantics: ForkSemantics::DenseSnapshot {
                bytes_per_branch: 64,
            },
            bytes_per_branch: 64,
            shared_prefix_bytes: 0,
            logical_tokens_per_unit: None,
            padded_tokens_per_unit: None,
            alignment: 4,
            read_only_after_init: false,
            exact_page_aligned: false,
        }],
    );
    assert_eq!(
        unaligned.compile().unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    // Huge branch byte sizes overflow total_branch_slab_bytes cleanly.
    let huge = StateSchema::new(
        "overflow-test",
        OptimizationLayer::PersistentExecution,
        vec![StateComponentSpec {
            name: "big".to_string(),
            kind: StateComponentKind::Custom,
            dtype: DType::U8,
            prefix_invariance: PrefixInvariance::NonShareable,
            fork_semantics: ForkSemantics::DenseSnapshot {
                bytes_per_branch: u64::MAX - 256,
            },
            bytes_per_branch: u64::MAX - 256,
            shared_prefix_bytes: 0,
            logical_tokens_per_unit: None,
            padded_tokens_per_unit: None,
            alignment: 128,
            read_only_after_init: false,
            exact_page_aligned: false,
        }],
    );
    let layout = huge.compile().unwrap();
    assert_eq!(
        layout.total_branch_slab_bytes(2).unwrap_err().code(),
        ErrorCode::InvalidConfig
    );
    assert_eq!(
        layout.component_offset_for_branch(ComponentSlot::new(99), BranchSlot::new(0)),
        None
    );
}
