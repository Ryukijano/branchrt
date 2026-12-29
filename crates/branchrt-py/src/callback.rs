//! GIL-safe Python callback adapter bridging Python world models into
//! [`branchrt_core::WorldModelAdapter`] (feature = `"python"`).
//!
//! Every adapter method acquires the GIL strictly inside [`Python::with_gil`]
//! while holding no engine locks (Invariant D4). Callers (such as
//! `CallbackEngine` in [`crate::python`]) must release the GIL via
//! `py.allow_threads(...)` before invoking [`crate::engine::EngineInner`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use branchrt_core::dtype::{DType, TensorSpec};
use branchrt_core::ids::{ModelId, StateHandle, StateId};
use branchrt_core::ledger::MemoryBuckets;
use branchrt_core::policy::{SnapshotMode, StateKind, TieBreakPolicy, TransferPolicy};
use branchrt_core::{
    ActionSpec, AdapterCapabilities, BranchError, FootprintEstimate, GoalSpec, ObjectiveSpec,
    OpaqueStateRef, RolloutShape, ScoreOutput, StepContext, StepMetrics, WorldModelAdapter,
};

/// Cloneable, thread-safe handle to an arbitrary Python state object.
///
/// Cloning increments only the outer [`Arc`] reference count (no GIL required).
/// When the final reference drops outside the GIL, PyO3 0.23 defers
/// `Py_DECREF` safely without blocking on or deadlocking with other threads.
#[derive(Clone, Debug)]
pub struct PyMeta(pub Arc<Py<PyAny>>);

impl PyMeta {
    /// Wraps an unbound Python object in [`PyMeta`].
    #[must_use]
    pub fn new(obj: Py<PyAny>) -> Self {
        Self(Arc::new(obj))
    }
}

/// [`WorldModelAdapter`] backed by a Python object implementing `encode`,
/// `fork_meta`, `step_batch`, and `score_batch` (plus optional `capabilities`
/// and `estimate_footprint`).
#[derive(Debug)]
pub struct PyCallbackAdapter {
    model_id: ModelId,
    adapter: Py<PyAny>,
    capabilities: AdapterCapabilities,
    fixed_bytes: u64,
    per_candidate_bytes: u64,
    next_state_id: AtomicU64,
}

impl PyCallbackAdapter {
    /// Constructs a [`PyCallbackAdapter`] around `adapter`.
    ///
    /// If `adapter` exposes a callable `capabilities()` method returning a
    /// `dict`, optional keys `action_dim`, `host_sync_ops_per_step`,
    /// `supports_prefix_share`, and `supports_uncertainty` override the
    /// constructor defaults.
    pub fn new(
        model_id: String,
        adapter: Py<PyAny>,
        fixed_bytes: Option<u64>,
        per_candidate_bytes: Option<u64>,
        action_dim: Option<usize>,
        host_sync_ops_per_step: Option<u32>,
    ) -> Result<Self, BranchError> {
        let model_id = ModelId::new(model_id)?;
        let fixed_bytes = fixed_bytes.unwrap_or(0);
        let per_candidate_bytes = per_candidate_bytes.unwrap_or(4096);
        let mut resolved_action_dim = action_dim.unwrap_or(1);
        let mut resolved_host_sync = host_sync_ops_per_step.unwrap_or(0);
        let mut supports_prefix_share = false;
        let mut supports_uncertainty = false;

        Python::with_gil(|py| -> Result<(), BranchError> {
            let bound = adapter.bind(py);
            if let Ok(cap_attr) = bound.getattr("capabilities") {
                if cap_attr.is_callable() {
                    let cap_obj = cap_attr.call0().map_err(|e| py_err("capabilities", e))?;
                    let cap_dict =
                        cap_obj
                            .downcast::<PyDict>()
                            .map_err(|_| BranchError::InvalidConfig {
                                detail: "adapter.capabilities() must return a dict".to_string(),
                            })?;
                    if let Some(v) = dict_opt::<usize>(cap_dict, "action_dim", "capabilities")? {
                        resolved_action_dim = v;
                    }
                    if let Some(v) =
                        dict_opt::<u32>(cap_dict, "host_sync_ops_per_step", "capabilities")?
                    {
                        resolved_host_sync = v;
                    }
                    if let Some(v) =
                        dict_opt::<bool>(cap_dict, "supports_prefix_share", "capabilities")?
                    {
                        supports_prefix_share = v;
                    }
                    if let Some(v) =
                        dict_opt::<bool>(cap_dict, "supports_uncertainty", "capabilities")?
                    {
                        supports_uncertainty = v;
                    }
                }
            }
            Ok(())
        })?;

        let snapshot_mode = if supports_prefix_share {
            SnapshotMode::ZeroCopySlab
        } else {
            SnapshotMode::FullClone
        };

        let capabilities = AdapterCapabilities {
            state_kind: StateKind::KvCachePaged,
            snapshot_mode,
            supports_prefix_share,
            supports_cuda_graph: false,
            supports_uncertainty,
            max_batch_hint: None,
            host_sync_ops_per_step: resolved_host_sync,
            dtypes: vec![DType::F32, DType::F16, DType::Bf16],
            action_spec: ActionSpec {
                dim: resolved_action_dim,
                layout_tag: "python_callback".to_string(),
                embodiment_tag: None,
                bounds: None,
                dt_s: None,
            },
            latent_layout: TensorSpec::new("python_latent", DType::F32, vec![1]),
        };

        Ok(Self {
            model_id,
            adapter,
            capabilities,
            fixed_bytes,
            per_candidate_bytes,
            next_state_id: AtomicU64::new(1),
        })
    }

    fn default_footprint(&self, req: &RolloutShape, warnings: Vec<String>) -> FootprintEstimate {
        let chunk = if req.chunk_size == 0 {
            req.num_candidates
        } else {
            req.chunk_size
        };
        let cow_bytes = self.per_candidate_bytes.saturating_mul(chunk as u64);
        FootprintEstimate {
            buckets: MemoryBuckets {
                weights_bytes: self.fixed_bytes,
                immutable_prefix_bytes: 0,
                cow_mutable_bytes: cow_bytes,
                transient_workspace_bytes: 0,
                host_pinned_staging_bytes: 0,
            },
            fixed_bytes: self.fixed_bytes,
            per_candidate_bytes: self.per_candidate_bytes,
            includes_transient_spike: false,
            warnings,
        }
    }
}

impl WorldModelAdapter for PyCallbackAdapter {
    type StateMeta = PyMeta;

    fn id(&self) -> &ModelId {
        &self.model_id
    }

    fn capabilities(&self) -> &AdapterCapabilities {
        &self.capabilities
    }

    fn estimate_footprint(&self, req: &RolloutShape) -> FootprintEstimate {
        let mut warnings = Vec::new();
        if req.transfer_policy == TransferPolicy::DeviceOnly
            && self.capabilities.host_sync_ops_per_step > 0
        {
            warnings.push("host sync ops present under DeviceOnly policy".to_string());
        }

        Python::with_gil(|py| {
            let bound = self.adapter.bind(py);
            let Ok(est_attr) = bound.getattr("estimate_footprint") else {
                return self.default_footprint(req, warnings);
            };
            if !est_attr.is_callable() {
                return self.default_footprint(req, warnings);
            }

            let Ok(shape_dict) = shape_to_pydict(py, req) else {
                warnings.push("failed to build shape dict for estimate_footprint".to_string());
                return self.default_footprint(req, warnings);
            };

            let raw = match est_attr.call1((shape_dict,)) {
                Ok(v) => v,
                Err(e) => {
                    warnings.push(format!(
                        "adapter.estimate_footprint raised {e}; using constructor defaults"
                    ));
                    return self.default_footprint(req, warnings);
                }
            };

            let Ok(d) = raw.downcast::<PyDict>() else {
                warnings.push(
                    "adapter.estimate_footprint did not return a dict; using constructor defaults"
                        .to_string(),
                );
                return self.default_footprint(req, warnings);
            };

            let chunk = if req.chunk_size == 0 {
                req.num_candidates
            } else {
                req.chunk_size
            };
            let default_cow = self.per_candidate_bytes.saturating_mul(chunk as u64);

            let weights_bytes = dict_opt::<u64>(d, "weights_bytes", "estimate_footprint")
                .ok()
                .flatten()
                .unwrap_or(self.fixed_bytes);
            let immutable_prefix_bytes =
                dict_opt::<u64>(d, "immutable_prefix_bytes", "estimate_footprint")
                    .ok()
                    .flatten()
                    .unwrap_or(0);
            let cow_mutable_bytes = dict_opt::<u64>(d, "cow_mutable_bytes", "estimate_footprint")
                .ok()
                .flatten()
                .or_else(|| {
                    dict_opt::<u64>(d, "active_kv_bytes", "estimate_footprint")
                        .ok()
                        .flatten()
                })
                .unwrap_or(default_cow);
            let transient_workspace_bytes =
                dict_opt::<u64>(d, "transient_workspace_bytes", "estimate_footprint")
                    .ok()
                    .flatten()
                    .unwrap_or(0);
            let host_pinned_staging_bytes =
                dict_opt::<u64>(d, "host_pinned_staging_bytes", "estimate_footprint")
                    .ok()
                    .flatten()
                    .unwrap_or(0);
            let est_fixed = dict_opt::<u64>(d, "fixed_bytes", "estimate_footprint")
                .ok()
                .flatten()
                .unwrap_or(weights_bytes.saturating_add(immutable_prefix_bytes));
            let est_per_cand = dict_opt::<u64>(d, "per_candidate_bytes", "estimate_footprint")
                .ok()
                .flatten()
                .unwrap_or(self.per_candidate_bytes);
            let includes_transient_spike =
                dict_opt::<bool>(d, "includes_transient_spike", "estimate_footprint")
                    .ok()
                    .flatten()
                    .unwrap_or(false);
            if let Ok(Some(extra_warnings)) =
                dict_opt::<Vec<String>>(d, "warnings", "estimate_footprint")
            {
                warnings.extend(extra_warnings);
            }

            FootprintEstimate {
                buckets: MemoryBuckets {
                    weights_bytes,
                    immutable_prefix_bytes,
                    cow_mutable_bytes,
                    transient_workspace_bytes,
                    host_pinned_staging_bytes,
                },
                fixed_bytes: est_fixed,
                per_candidate_bytes: est_per_cand,
                includes_transient_spike,
                warnings,
            }
        })
    }

    fn encode(
        &self,
        obs_specs: &[TensorSpec],
        ctx: &StepContext,
    ) -> Result<(OpaqueStateRef, Self::StateMeta), BranchError> {
        let meta = Python::with_gil(|py| -> Result<PyMeta, BranchError> {
            let obs_items: Vec<(&str, &str, Vec<usize>)> = obs_specs
                .iter()
                .map(|s| (s.name.as_str(), s.dtype.as_str(), s.shape.clone()))
                .collect();
            let obs_list = PyList::new(py, obs_items).map_err(|e| py_err("encode", e))?;
            let ctx_dict = ctx_to_pydict(py, ctx).map_err(|e| py_err("encode", e))?;
            let out = self
                .adapter
                .bind(py)
                .call_method1("encode", (obs_list, ctx_dict))
                .map_err(|e| py_err("encode", e))?;
            Ok(PyMeta::new(out.unbind()))
        })?;

        let id = self.next_state_id.fetch_add(1, Ordering::Relaxed);
        let state_ref = OpaqueStateRef {
            state: StateHandle::new(StateId::new(id), 0),
            snapshot_mode: self.capabilities.snapshot_mode,
            byte_len: self.fixed_bytes,
            frozen: true,
        };
        Ok((state_ref, meta))
    }

    fn fork_meta(
        &self,
        parent: &Self::StateMeta,
        n_branches: usize,
    ) -> Result<Vec<Self::StateMeta>, BranchError> {
        Python::with_gil(|py| {
            let out = self
                .adapter
                .bind(py)
                .call_method1("fork_meta", (parent.0.bind(py), n_branches))
                .map_err(|e| py_err("fork_meta", e))?;
            let items = extract_py_sequence(&out, "fork_meta")?;
            if items.len() != n_branches {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "fork_meta returned {} items, expected {n_branches}",
                        items.len()
                    ),
                });
            }
            Ok(items)
        })
    }

    fn step_batch(
        &self,
        state_in: &[Self::StateMeta],
        action_spec: &TensorSpec,
        ctx: &StepContext,
    ) -> Result<(Vec<Self::StateMeta>, StepMetrics), BranchError> {
        Python::with_gil(|py| {
            let states_list = PyList::new(py, state_in.iter().map(|m| m.0.bind(py)))
                .map_err(|e| py_err("step_batch", e))?;
            let action_tuple = (
                action_spec.name.as_str(),
                action_spec.dtype.as_str(),
                action_spec.shape.clone(),
            );
            let ctx_dict = ctx_to_pydict(py, ctx).map_err(|e| py_err("step_batch", e))?;

            let out = self
                .adapter
                .bind(py)
                .call_method1("step_batch", (states_list, action_tuple, ctx_dict))
                .map_err(|e| py_err("step_batch", e))?;

            let tup = out
                .downcast::<PyTuple>()
                .map_err(|_| BranchError::InvalidConfig {
                    detail: "step_batch must return (next_states, metrics_dict_or_none)"
                        .to_string(),
                })?;
            if tup.len() != 2 {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "step_batch returned {}-tuple, expected 2-tuple (next_states, metrics)",
                        tup.len()
                    ),
                });
            }

            let next_raw = tup.get_item(0).map_err(|e| py_err("step_batch", e))?;
            let next_states = extract_py_sequence(&next_raw, "step_batch")?;
            if next_states.len() != state_in.len() {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "step_batch returned {} states for {} inputs",
                        next_states.len(),
                        state_in.len()
                    ),
                });
            }

            let metrics_raw = tup.get_item(1).map_err(|e| py_err("step_batch", e))?;
            let metrics = parse_step_metrics(&metrics_raw, state_in.len() as u64)?;

            Ok((next_states, metrics))
        })
    }

    fn score_batch(
        &self,
        states: &[Self::StateMeta],
        goal: &GoalSpec,
        objective: &ObjectiveSpec,
    ) -> Result<ScoreOutput, BranchError> {
        let obj_str = match objective {
            ObjectiveSpec::MeanNegL1 { .. } => "mean_neg_l1",
            ObjectiveSpec::NegMseLastStep => "neg_mse_last_step",
            ObjectiveSpec::CounterfactualContrast => "counterfactual_contrast",
            ObjectiveSpec::WeightedReturn { .. } => "weighted_return",
        };

        Python::with_gil(|py| {
            let states_list = PyList::new(py, states.iter().map(|m| m.0.bind(py)))
                .map_err(|e| py_err("score_batch", e))?;
            let out = self
                .adapter
                .bind(py)
                .call_method1("score_batch", (states_list, goal.goal_id.as_str(), obj_str))
                .map_err(|e| py_err("score_batch", e))?;

            let (scores_fp32, uncertainties) = parse_score_output(&out)?;
            if scores_fp32.len() != states.len() {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "score_batch returned {} scores for {} states",
                        scores_fp32.len(),
                        states.len()
                    ),
                });
            }
            if let Some(idx) = scores_fp32.iter().position(|s| !s.is_finite()) {
                return Err(BranchError::InvalidConfig {
                    detail: format!("score_batch returned non-finite score at index {idx}"),
                });
            }
            if let Some(ref uncs) = uncertainties {
                if uncs.len() != states.len() {
                    return Err(BranchError::InvalidConfig {
                        detail: format!(
                            "score_batch returned {} uncertainties for {} states",
                            uncs.len(),
                            states.len()
                        ),
                    });
                }
                if let Some(idx) = uncs.iter().position(|u| !u.is_finite()) {
                    return Err(BranchError::InvalidConfig {
                        detail: format!(
                            "score_batch returned non-finite uncertainty at index {idx}"
                        ),
                    });
                }
            }

            Ok(ScoreOutput {
                scores_fp32,
                uncertainties,
                tie_break: TieBreakPolicy::LowestIndex,
            })
        })
    }
}

fn py_err(op: &str, err: PyErr) -> BranchError {
    BranchError::InvalidConfig {
        detail: format!("python callback {op} failed: {err}"),
    }
}

fn dict_opt<'py, T>(d: &Bound<'py, PyDict>, key: &str, op: &str) -> Result<Option<T>, BranchError>
where
    T: FromPyObject<'py>,
{
    match d.get_item(key).map_err(|e| py_err(op, e))? {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => v.extract::<T>().map(Some).map_err(|e| py_err(op, e)),
    }
}

fn extract_py_sequence(obj: &Bound<'_, PyAny>, op: &str) -> Result<Vec<PyMeta>, BranchError> {
    if let Ok(list) = obj.downcast::<PyList>() {
        return Ok(list.iter().map(|item| PyMeta::new(item.unbind())).collect());
    }
    if let Ok(tup) = obj.downcast::<PyTuple>() {
        return Ok(tup.iter().map(|item| PyMeta::new(item.unbind())).collect());
    }
    Err(BranchError::InvalidConfig {
        detail: format!("{op} expected a list or tuple"),
    })
}

fn parse_step_metrics(
    raw: &Bound<'_, PyAny>,
    default_step_calls: u64,
) -> Result<StepMetrics, BranchError> {
    if raw.is_none() {
        return Ok(StepMetrics {
            step_calls: default_step_calls,
            host_copy_bytes: 0,
            host_sync_ops: 0,
            duration_ns: 0,
        });
    }
    let d = raw
        .downcast::<PyDict>()
        .map_err(|_| BranchError::InvalidConfig {
            detail: "step_batch metrics must be a dict or None".to_string(),
        })?;
    Ok(StepMetrics {
        step_calls: dict_opt::<u64>(d, "step_calls", "step_batch")?.unwrap_or(default_step_calls),
        host_copy_bytes: dict_opt::<u64>(d, "host_copy_bytes", "step_batch")?.unwrap_or(0),
        host_sync_ops: dict_opt::<u32>(d, "host_sync_ops", "step_batch")?.unwrap_or(0),
        duration_ns: dict_opt::<u64>(d, "duration_ns", "step_batch")?.unwrap_or(0),
    })
}

fn parse_score_output(raw: &Bound<'_, PyAny>) -> Result<(Vec<f32>, Option<Vec<f32>>), BranchError> {
    if let Ok(d) = raw.downcast::<PyDict>() {
        let scores_obj = d
            .get_item("scores")
            .map_err(|e| py_err("score_batch", e))?
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: "score_batch dict missing 'scores'".to_string(),
            })?;
        let scores = extract_f32_seq(&scores_obj, "score_batch")?;
        let uncs = match d
            .get_item("uncertainties")
            .map_err(|e| py_err("score_batch", e))?
        {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => Some(extract_f32_seq(&v, "score_batch")?),
        };
        return Ok((scores, uncs));
    }

    if let Ok(tup) = raw.downcast::<PyTuple>() {
        if tup.len() != 2 {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "score_batch tuple must have length 2 (scores, uncertainties), got {}",
                    tup.len()
                ),
            });
        }
        let s_raw = tup.get_item(0).map_err(|e| py_err("score_batch", e))?;
        let u_raw = tup.get_item(1).map_err(|e| py_err("score_batch", e))?;
        let scores = extract_f32_seq(&s_raw, "score_batch")?;
        let uncs = if u_raw.is_none() {
            None
        } else {
            Some(extract_f32_seq(&u_raw, "score_batch")?)
        };
        return Ok((scores, uncs));
    }

    if raw.downcast::<PyList>().is_ok() {
        let scores = extract_f32_seq(raw, "score_batch")?;
        return Ok((scores, None));
    }

    Err(BranchError::InvalidConfig {
        detail: "score_batch must return list[float], (list[float], list[float] | None), or dict"
            .to_string(),
    })
}

fn extract_f32_seq(obj: &Bound<'_, PyAny>, op: &str) -> Result<Vec<f32>, BranchError> {
    if let Ok(list) = obj.downcast::<PyList>() {
        return list
            .iter()
            .map(|v| v.extract::<f32>().map_err(|e| py_err(op, e)))
            .collect();
    }
    if let Ok(tup) = obj.downcast::<PyTuple>() {
        return tup
            .iter()
            .map(|v| v.extract::<f32>().map_err(|e| py_err(op, e)))
            .collect();
    }
    Err(BranchError::InvalidConfig {
        detail: format!("{op} expected list or tuple of floats"),
    })
}

fn ctx_to_pydict<'py>(py: Python<'py>, ctx: &StepContext) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("exec_id", ctx.exec_id.get())?;
    d.set_item("stream_id", ctx.stream_id.get())?;
    d.set_item("storage_dtype", ctx.precision.storage_dtype.as_str())?;
    d.set_item("accum_dtype", ctx.precision.accum_dtype.as_str())?;
    match ctx.transfer_policy {
        TransferPolicy::DeviceOnly => {
            d.set_item("transfer_policy", "device_only")?;
        }
        TransferPolicy::AllowStagedCopy { max_bytes } => {
            d.set_item("transfer_policy", "allow_staged_copy")?;
            d.set_item("max_staged_bytes", max_bytes)?;
        }
    }
    d.set_item("seed", ctx.seed)?;
    d.set_item("cancelled", ctx.cancelled)?;
    Ok(d)
}

fn shape_to_pydict<'py>(py: Python<'py>, req: &RolloutShape) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("num_candidates", req.num_candidates)?;
    d.set_item("chunk_size", req.chunk_size)?;
    d.set_item("horizon", req.horizon)?;
    d.set_item("action_repeat", req.action_repeat)?;
    d.set_item("storage_dtype", req.precision.storage_dtype.as_str())?;
    d.set_item("accum_dtype", req.precision.accum_dtype.as_str())?;
    match req.transfer_policy {
        TransferPolicy::DeviceOnly => {
            d.set_item("transfer_policy", "device_only")?;
        }
        TransferPolicy::AllowStagedCopy { max_bytes } => {
            d.set_item("transfer_policy", "allow_staged_copy")?;
            d.set_item("max_staged_bytes", max_bytes)?;
        }
    }
    Ok(d)
}
