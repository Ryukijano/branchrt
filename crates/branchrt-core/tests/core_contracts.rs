//! Integration tests verifying `branchrt-core` public contracts and invariants.

use std::str::FromStr;

use branchrt_core::{
    checked_same_dtype, suggest_chunk_size, ActionSpec, AdapterCapabilities, BranchError,
    CapabilityManifest, DType, DeviceArch, DeviceManifest, DeviceSpec, ErrorCode, EventId, ExecId,
    FootprintEstimate, GoalSpec, KernelManifest, MemoryBucket, MemoryBuckets, MemoryLedger,
    MemoryLedgerConfig, ModelId, ObjectiveSpec, OpaqueStateRef, PrecisionPolicy, ReservationState,
    RolloutShape, ScoreOutput, SlabId, SnapshotMode, StateHandle, StateId, StateKind, StepContext,
    StepMetrics, StreamId, TensorSpec, TieBreakPolicy, TraceEvent, TraceEventKind, TransferPolicy,
    WorldModelAdapter, SCHEMA_VERSION,
};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[test]
fn typed_ids_and_generation_checks() {
    let sid = StateId::new(42);
    assert_eq!(sid.to_string(), "state-42");
    assert_eq!(StateId::from_str("state-42").unwrap(), sid);
    assert_eq!(StateId::from_str("42").unwrap(), sid);
    assert!(StateId::from_str("not-a-number").is_err());

    let slab = SlabId::new(7);
    assert_eq!(slab.to_string(), "slab-7");
    assert_eq!(SlabId::from_str("slab-7").unwrap(), slab);

    let exec = ExecId::new(99);
    assert_eq!(exec.to_string(), "exec-99");
    assert_eq!(branchrt_core::BranchId::new(3).to_string(), "branch-3");

    let model = ModelId::new("robojepa-1b").unwrap();
    assert_eq!(model.as_str(), "robojepa-1b");
    assert!(ModelId::new("   ").is_err());

    let handle = StateHandle::new(sid, 5);
    assert!(handle.check_generation("state", sid.get(), Some(5)).is_ok());
    let err = handle
        .check_generation("state", sid.get(), Some(6))
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::HandleExpired);
    assert!(err.is_retryable());
}

#[test]
fn dtype_byte_sizes_and_no_hidden_upcasts() {
    assert_eq!(DType::F64.byte_size(), 8);
    assert_eq!(DType::I64.byte_size(), 8);
    assert_eq!(DType::F32.byte_size(), 4);
    assert_eq!(DType::Tf32.byte_size(), 4);
    assert_eq!(DType::I32.byte_size(), 4);
    assert_eq!(DType::Bf16.byte_size(), 2);
    assert_eq!(DType::F16.byte_size(), 2);
    assert_eq!(DType::I16.byte_size(), 2);
    assert_eq!(DType::Fp8E4M3.byte_size(), 1);
    assert_eq!(DType::Fp8E5M2.byte_size(), 1);
    assert_eq!(DType::I8.byte_size(), 1);
    assert_eq!(DType::U8.byte_size(), 1);
    assert_eq!(DType::Bool.byte_size(), 1);

    let spec = TensorSpec::new("kv_layer", DType::F16, vec![64, 4, 8, 602, 128]);
    assert_eq!(spec.checked_bytes().unwrap(), 64 * 4 * 8 * 602 * 128 * 2);

    let err = checked_same_dtype(DType::F16, DType::F32).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);
    assert!(!err.is_retryable());

    let bad = PrecisionPolicy {
        storage_dtype: DType::F16,
        accum_dtype: DType::F16,
    };
    assert_eq!(bad.validate().unwrap_err().code(), ErrorCode::InvalidConfig);
    assert!(PrecisionPolicy::with_fp32_accum(DType::Bf16)
        .validate()
        .is_ok());

    let overflow_spec = TensorSpec::new("huge", DType::F64, vec![usize::MAX, 4]);
    assert_eq!(
        overflow_spec.checked_bytes().unwrap_err().code(),
        ErrorCode::InvalidConfig
    );
}

#[test]
fn transfer_policy_device_only_rejects_host_copy() {
    let policy = TransferPolicy::default();
    assert_eq!(policy, TransferPolicy::DeviceOnly);

    let err = policy
        .check_host_copy("features.cpu()", 255 * MIB)
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnexpectedHostCopy);
    assert!(!err.is_retryable());
    assert!(matches!(
        err,
        BranchError::UnexpectedHostCopy {
            bytes,
            max_allowed_bytes: 0,
            ..
        } if bytes == 255 * MIB
    ));

    let staged = TransferPolicy::AllowStagedCopy {
        max_bytes: 64 * MIB,
    };
    assert!(staged.check_host_copy("debug_snapshot", 32 * MIB).is_ok());
    assert_eq!(
        staged
            .check_host_copy("oversized_dump", 65 * MIB)
            .unwrap_err()
            .code(),
        ErrorCode::UnexpectedHostCopy
    );
}

#[test]
fn ledger_preflight_admission_and_suggested_chunk_robojepa_1b_model() {
    // Models the verified RoboJEPA 1B t0_memory numbers on a 60 GiB planning bar:
    // weights 3.79 GiB, prefix ~0.5 GiB, KV 0.367 GiB/cand + 1x cache-fill transient spike.
    let kv_per_cand: u64 = 367 * MIB;
    let transient_per_cand: u64 = 367 * MIB;
    let per_cand_peak = kv_per_cand + transient_per_cand;

    let cfg = MemoryLedgerConfig::new(DeviceArch::Gh200Sm90, 60 * GIB, 2 * GIB, None).unwrap();
    assert!(!cfg.unified_memory);
    assert_eq!(cfg.effective_ceiling(), 58 * GIB);

    let ledger = MemoryLedger::new(cfg);

    let fixed = MemoryBuckets {
        weights_bytes: 4 * GIB,
        immutable_prefix_bytes: 512 * MIB,
        ..MemoryBuckets::zero()
    };

    // B=128 should be rejected with a concrete suggested_chunk < 128.
    let req_128 = MemoryBuckets {
        cow_mutable_bytes: 128 * kv_per_cand,
        transient_workspace_bytes: 128 * transient_per_cand,
        ..fixed
    };
    let err = ledger
        .check_admission(&req_128, Some(per_cand_peak), Some(128))
        .unwrap_err();
    match err {
        BranchError::InsufficientMemoryBudget {
            required_bytes,
            available_bytes,
            suggested_chunk,
            bucket,
            unified_memory,
        } => {
            assert!(required_bytes > available_bytes);
            assert_eq!(available_bytes, 58 * GIB);
            assert!(!unified_memory);
            assert!(matches!(
                bucket,
                MemoryBucket::CowMutable | MemoryBucket::TransientWorkspace
            ));
            let chunk = suggested_chunk.expect("expected feasible suggested_chunk");
            assert!(chunk > 0 && chunk < 128);
            // The suggested chunk must pass admission.
            let req_suggested = MemoryBuckets {
                cow_mutable_bytes: chunk as u64 * kv_per_cand,
                transient_workspace_bytes: chunk as u64 * transient_per_cand,
                ..fixed
            };
            assert!(ledger
                .check_admission(&req_suggested, Some(per_cand_peak), Some(chunk))
                .is_ok());
        }
        other => panic!("expected InsufficientMemoryBudget, got {other:?}"),
    }

    // B=64 fits inside the 58 GiB effective ceiling.
    let req_64 = MemoryBuckets {
        cow_mutable_bytes: 64 * kv_per_cand,
        transient_workspace_bytes: 64 * transient_per_cand,
        ..fixed
    };
    assert!(ledger
        .check_admission(&req_64, Some(per_cand_peak), Some(64))
        .is_ok());

    // Helper edge cases.
    assert_eq!(suggest_chunk_size(100, 120, 10, 8), None);
    assert_eq!(suggest_chunk_size(100, 95, 10, 8), None);
    assert_eq!(suggest_chunk_size(100, 20, 0, 8), None);
    assert_eq!(suggest_chunk_size(200, 20, 10, 8), Some(8));
}

#[test]
fn unified_memory_gb10_vs_discrete_h200_l40s_accounting() {
    assert!(DeviceArch::Gb10Sm121.is_unified_memory());
    assert!(!DeviceArch::L40sSm89.is_unified_memory());
    assert!(!DeviceArch::H200Sm90.is_unified_memory());
    assert!(!DeviceArch::Gh200Sm90.is_unified_memory());

    assert_eq!(DeviceArch::Gb10Sm121.sm_tag(), "sm_121");
    assert_eq!(DeviceArch::Gb10Sm121.cuda_compile_target(), "sm_121a");
    assert_eq!(DeviceArch::L40sSm89.sm_tag(), "sm_89");
    assert_eq!(DeviceArch::L40sSm89.cuda_compile_target(), "sm_89");
    assert_eq!(DeviceArch::H200Sm90.sm_tag(), "sm_90");
    assert_eq!(DeviceArch::H200Sm90.cuda_compile_target(), "sm_90");

    let req = MemoryBuckets {
        weights_bytes: 2 * GIB,
        immutable_prefix_bytes: GIB,
        cow_mutable_bytes: 4 * GIB,
        transient_workspace_bytes: GIB,
        host_pinned_staging_bytes: 3 * GIB,
    };
    assert_eq!(req.device_total().unwrap(), 8 * GIB);
    assert_eq!(req.total_all().unwrap(), 11 * GIB);

    // Ceiling = 10 GiB (12 - 2 margin).
    let gb10 = MemoryLedger::new(
        MemoryLedgerConfig::new(DeviceArch::Gb10Sm121, 12 * GIB, 2 * GIB, None).unwrap(),
    );
    let h200 = MemoryLedger::new(
        MemoryLedgerConfig::new(DeviceArch::H200Sm90, 12 * GIB, 2 * GIB, Some(4 * GIB)).unwrap(),
    );
    let l40s = MemoryLedger::new(
        MemoryLedgerConfig::new(DeviceArch::L40sSm89, 12 * GIB, 2 * GIB, Some(2 * GIB)).unwrap(),
    );

    // GB10 unified memory charges host_pinned_staging_bytes (11 GiB > 10 GiB -> reject).
    let gb10_err = gb10.check_admission(&req, None, None).unwrap_err();
    assert!(matches!(
        gb10_err,
        BranchError::InsufficientMemoryBudget {
            required_bytes,
            available_bytes,
            unified_memory: true,
            ..
        } if required_bytes == 11 * GIB && available_bytes == 10 * GIB
    ));

    // H200 discrete sees 8 GiB <= 10 GiB VRAM and 3 GiB <= 4 GiB host pinned -> pass.
    assert!(h200.check_admission(&req, None, None).is_ok());

    // L40S discrete sees 8 GiB <= 10 GiB VRAM, but 3 GiB > 2 GiB host pinned cap -> reject.
    let l40s_err = l40s.check_admission(&req, None, None).unwrap_err();
    assert!(matches!(
        l40s_err,
        BranchError::InsufficientMemoryBudget {
            bucket: MemoryBucket::HostPinnedStaging,
            unified_memory: false,
            ..
        }
    ));

    // Reject invalid safety margin > budget.
    assert_eq!(
        MemoryLedgerConfig::new(DeviceArch::H200Sm90, 4 * GIB, 5 * GIB, None)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidConfig
    );
}

#[test]
fn deferred_reclamation_and_zero_leak_accounting() {
    let mut ledger = MemoryLedger::new(
        MemoryLedgerConfig::new(DeviceArch::H200Sm90, 16 * GIB, GIB, None).unwrap(),
    );
    let baseline = MemoryBuckets {
        weights_bytes: 2 * GIB,
        ..MemoryBuckets::zero()
    };
    let exec_base = ExecId::new(1);
    let exec_rollout = ExecId::new(2);
    let _base_id = ledger
        .reserve(exec_base, Some(SlabId::new(1)), baseline, None, None)
        .unwrap();

    let rollout_req = MemoryBuckets {
        immutable_prefix_bytes: GIB,
        cow_mutable_bytes: 4 * GIB,
        transient_workspace_bytes: 2 * GIB,
        ..MemoryBuckets::zero()
    };
    let resv_id = ledger
        .reserve(exec_rollout, Some(SlabId::new(2)), rollout_req, None, None)
        .unwrap();
    assert_eq!(ledger.occupied_accounted_bytes().unwrap(), 9 * GIB);
    assert_eq!(ledger.peak_accounted_bytes(), 9 * GIB);
    assert_eq!(ledger.available_bytes().unwrap(), 6 * GIB);

    let ev = EventId::new(50);
    ledger.begin_release(resv_id, ev).unwrap();
    // Bytes MUST remain accounted while event is pending (Invariant M4).
    assert_eq!(ledger.occupied_accounted_bytes().unwrap(), 9 * GIB);
    assert_eq!(ledger.pending_release_buckets(), rollout_req);
    assert!(!ledger.is_zero_leak(&baseline).unwrap());
    assert!(ledger.assert_zero_leak(&baseline).is_err());
    assert_eq!(
        ledger.reservations_for_exec(exec_rollout)[0].state,
        ReservationState::PendingRelease { event_id: ev }
    );

    // Wrong event ID must be refused.
    assert_eq!(
        ledger
            .mark_reclaimed(resv_id, EventId::new(51))
            .unwrap_err()
            .code(),
        ErrorCode::InvalidConfig
    );
    assert_eq!(ledger.occupied_accounted_bytes().unwrap(), 9 * GIB);

    // Matching event releases bytes and restores exact baseline (zero leak).
    let reclaimed = ledger.mark_reclaimed(resv_id, ev).unwrap();
    assert_eq!(reclaimed, rollout_req);
    assert_eq!(ledger.occupied_accounted_bytes().unwrap(), 2 * GIB);
    assert_eq!(ledger.peak_accounted_bytes(), 9 * GIB);
    assert!(ledger.assert_zero_leak(&baseline).is_ok());

    // Double reclaim must fail cleanly.
    assert_eq!(
        ledger.mark_reclaimed(resv_id, ev).unwrap_err().code(),
        ErrorCode::HandleExpired
    );
}

struct MockAdapter {
    id: ModelId,
    caps: AdapterCapabilities,
}

#[derive(Debug, Clone)]
struct MockMeta {
    step: usize,
    tag: String,
}

impl WorldModelAdapter for MockAdapter {
    type StateMeta = MockMeta;

    fn id(&self) -> &ModelId {
        &self.id
    }

    fn capabilities(&self) -> &AdapterCapabilities {
        &self.caps
    }

    fn estimate_footprint(&self, req: &RolloutShape) -> FootprintEstimate {
        let per_cand = 64 * MIB;
        let cow = req.chunk_size as u64 * per_cand;
        FootprintEstimate {
            buckets: MemoryBuckets {
                weights_bytes: 512 * MIB,
                cow_mutable_bytes: cow,
                ..MemoryBuckets::zero()
            },
            fixed_bytes: 512 * MIB,
            per_candidate_bytes: per_cand,
            includes_transient_spike: true,
            warnings: Vec::new(),
        }
    }

    fn encode(
        &self,
        _obs_specs: &[TensorSpec],
        _ctx: &StepContext,
    ) -> Result<(OpaqueStateRef, Self::StateMeta), BranchError> {
        Ok((
            OpaqueStateRef {
                state: StateHandle::new(StateId::new(1), 1),
                snapshot_mode: self.caps.snapshot_mode,
                byte_len: 16 * MIB,
                frozen: true,
            },
            MockMeta {
                step: 0,
                tag: "root".to_string(),
            },
        ))
    }

    fn fork_meta(
        &self,
        parent: &Self::StateMeta,
        n_branches: usize,
    ) -> Result<Vec<Self::StateMeta>, BranchError> {
        Ok((0..n_branches)
            .map(|i| MockMeta {
                step: parent.step,
                tag: format!("{}_b{i}", parent.tag),
            })
            .collect())
    }

    fn step_batch(
        &self,
        state_in: &[Self::StateMeta],
        _action_spec: &TensorSpec,
        ctx: &StepContext,
    ) -> Result<(Vec<Self::StateMeta>, StepMetrics), BranchError> {
        if ctx.cancelled {
            return Err(BranchError::Cancelled {
                exec_id: ctx.exec_id,
                stage: "step_batch".to_string(),
            });
        }
        let next = state_in
            .iter()
            .map(|s| MockMeta {
                step: s.step + 1,
                tag: s.tag.clone(),
            })
            .collect();
        Ok((
            next,
            StepMetrics {
                step_calls: 1,
                host_copy_bytes: 0,
                host_sync_ops: 0,
                duration_ns: 1_000,
            },
        ))
    }

    fn score_batch(
        &self,
        states: &[Self::StateMeta],
        _goal: &GoalSpec,
        _objective: &ObjectiveSpec,
    ) -> Result<ScoreOutput, BranchError> {
        Ok(ScoreOutput {
            scores_fp32: vec![-0.1_f32; states.len()],
            uncertainties: Some(vec![0.02_f32; states.len()]),
            tie_break: TieBreakPolicy::LowestIndex,
        })
    }
}

#[test]
fn adapter_trait_manifest_and_trace_json_serialization() {
    let caps = AdapterCapabilities {
        state_kind: StateKind::BeliefAndPhysics,
        snapshot_mode: SnapshotMode::PrefixReplayFallback,
        supports_prefix_share: false,
        supports_cuda_graph: false,
        supports_uncertainty: true,
        max_batch_hint: Some(64),
        host_sync_ops_per_step: 0,
        dtypes: vec![DType::F16, DType::F32],
        action_spec: ActionSpec {
            dim: 7,
            layout_tag: "surgical_pose_jaw".to_string(),
            embodiment_tag: Some("dvrk_psm".to_string()),
            bounds: None,
            dt_s: Some(0.05),
        },
        latent_layout: TensorSpec::new("belief", DType::F16, vec![256, 128]),
    };
    let adapter = MockAdapter {
        id: ModelId::new("geosurg-wam-sim").unwrap(),
        caps: caps.clone(),
    };
    let ctx = StepContext {
        exec_id: ExecId::new(10),
        stream_id: StreamId::new(0),
        precision: PrecisionPolicy::with_fp32_accum(DType::F16),
        transfer_policy: TransferPolicy::DeviceOnly,
        seed: 1234,
        cancelled: false,
    };
    let shape = RolloutShape {
        num_candidates: 128,
        chunk_size: 32,
        horizon: 5,
        action_repeat: 2,
        precision: ctx.precision,
        transfer_policy: ctx.transfer_policy,
    };
    assert_eq!(adapter.estimate_footprint(&shape).fixed_bytes, 512 * MIB);
    let (root_ref, root_meta) = adapter.encode(&[], &ctx).unwrap();
    assert!(root_ref.frozen);
    assert_eq!(root_ref.snapshot_mode, SnapshotMode::PrefixReplayFallback);
    let branches = adapter.fork_meta(&root_meta, 4).unwrap();
    assert_eq!(branches.len(), 4);
    let (stepped, metrics) = adapter
        .step_batch(
            &branches,
            &TensorSpec::new("act", DType::F32, vec![4, 7]),
            &ctx,
        )
        .unwrap();
    assert_eq!(stepped[0].step, 1);
    assert_eq!(metrics.host_copy_bytes, 0);
    let scored = adapter
        .score_batch(
            &stepped,
            &GoalSpec {
                goal_id: "g0".to_string(),
                target_steps: None,
                layout: TensorSpec::new("goal", DType::F16, vec![256, 128]),
            },
            &ObjectiveSpec::CounterfactualContrast,
        )
        .unwrap();
    assert_eq!(scored.scores_fp32.len(), 4);
    assert!(scored.uncertainties.is_some());

    let manifest = CapabilityManifest {
        schema_version: SCHEMA_VERSION.to_string(),
        devices: vec![DeviceManifest {
            spec: DeviceSpec::new(0, DeviceArch::Gb10Sm121, 128 * GIB),
            budget_bytes: Some(100 * GIB),
        }],
        models: vec![(adapter.id().clone(), caps)],
        kernels: vec![KernelManifest {
            name: "fused_se3_step".to_string(),
            track: "cutile-rs".to_string(),
            archs: vec![DeviceArch::Gb10Sm121, DeviceArch::H200Sm90],
            version: "0.1.0".to_string(),
            fallback: Some("cuda-cpp".to_string()),
        }],
        max_concurrent_execs: 2,
        allow_host_copy_default: false,
    };
    let manifest_json = manifest.to_json();
    assert!(manifest_json.contains("\"schema_version\":\"branchrt.core.v0.1\""));
    assert!(manifest_json.contains("\"arch\":\"gb10_sm121\""));
    assert!(manifest_json.contains("\"unified_memory\":true"));
    assert!(manifest_json.contains("\"nominal_bw_gbs\":273"));
    assert!(manifest_json.contains("\"snapshot_mode\":\"prefix_replay_fallback\""));
    assert!(manifest_json.contains("\"fallback\":\"cuda-cpp\""));

    let ev = TraceEvent::new(
        1_798_240_000_000,
        ExecId::new(10),
        Some(ModelId::new("geosurg-wam-sim").unwrap()),
        Some(DeviceArch::H200Sm90),
        Some(1234),
        TraceEventKind::HostCopyBlocked,
        4 * GIB,
        0,
        0,
        2500,
        "blocked \"features.cpu()\"\nline2\\end",
    );
    let ev_json = ev.to_json();
    assert!(ev_json.contains("\"kind\":\"host_copy_blocked\""));
    assert!(ev_json.contains("\"exec_id\":\"exec-10\""));
    assert!(ev_json.contains("\\\"features.cpu()\\\"\\nline2\\\\end"));

    let ctrl = branchrt_core::json_escape("a\tb\rc\u{0007}d");
    assert_eq!(ctrl, "a\\tb\\rc\\u0007d");
}
