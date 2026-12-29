//! `branchrt._native` — PyO3 extension module (`--features python`).
//!
//! Thin layer only: every method converts arguments, releases the GIL around
//! blocking/engine work via `py.allow_threads` (Invariant D4), and maps
//! [`BranchError`] to the `branchrt.BranchError` exception with the stable
//! `ErrorCode`. No scheduling or arena logic lives here.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use branchrt_core::dtype::{DType, TensorSpec};
use branchrt_core::ids::{ExecId, StateHandle, StateId};
use branchrt_core::ledger::MemoryLedgerConfig;
use branchrt_core::policy::{PrecisionPolicy, RetentionPolicy, TransferPolicy};
use branchrt_core::{BranchError, GoalSpec, ObjectiveSpec};
use branchrt_sched::executor::{ExecutionRequest, ExecutionResult, ExecutionStatus};
use branchrt_sched::mock::MockAdapter;
use branchrt_sched::{CancelMode, CancellationToken};

use crate::callback::PyCallbackAdapter;
use crate::dlpack::{parse_dtype, DlpackImport, ImportExpectation};
use crate::engine::{AdapterFactory, EngineInner, MockAdapterFactory};
use crate::errors::StructuredError;

create_exception!(
    branchrt,
    BranchErrorPy,
    PyException,
    "BranchRT structured error. Carries `.code`, `.suggested_action`, and `.retryable`."
);

/// Converts a [`BranchError`] into `branchrt.BranchError` with attributes.
fn to_py_err(py: Python<'_>, e: &BranchError) -> PyErr {
    let s = StructuredError::from(e);
    let err = BranchErrorPy::new_err(s.message.clone());
    // Attach structured fields; ignore attribute-set failures (never mask
    // the original error).
    let _ = err.value(py).setattr("code", s.code);
    let _ = err
        .value(py)
        .setattr("suggested_action", s.suggested_action);
    let _ = err.value(py).setattr("retryable", s.retryable);
    err
}

fn py_err<T>(py: Python<'_>, r: Result<T, BranchError>) -> PyResult<T> {
    r.map_err(|e| to_py_err(py, &e))
}

/// Generation-checked state handle exposed to Python. Immutable; copies are
/// cheap and safe — staleness is enforced server-side by generation.
#[pyclass(name = "StateHandle", frozen)]
#[derive(Debug, Clone)]
pub struct PyStateHandle {
    /// Raw slot id (`state-N` when formatted).
    #[pyo3(get)]
    pub id: u64,
    /// Generation captured at creation.
    #[pyo3(get)]
    pub generation: u64,
}

impl PyStateHandle {
    fn to_core(&self) -> StateHandle {
        StateHandle::new(StateId::new(self.id), self.generation)
    }
    fn from_core(h: StateHandle) -> Self {
        Self {
            id: h.id.get(),
            generation: h.generation,
        }
    }
}

/// Registered model handle — a lightweight name token; adapter construction
/// goes through the [`AdapterFactory`](crate::engine::AdapterFactory) seam.
#[pyclass(name = "ModelHandle", frozen)]
#[derive(Debug, Clone)]
pub struct PyModelHandle {
    /// Model identifier string.
    #[pyo3(get)]
    pub model_id: String,
}

/// Caller-held cooperative cancellation token.
#[pyclass(name = "ExecToken")]
#[derive(Debug)]
pub struct PyExecToken {
    /// Exec id this token will steer (`None` until bound by `execute`).
    #[pyo3(get)]
    pub exec_id: Option<u64>,
    token: CancellationToken,
}

#[pymethods]
impl PyExecToken {
    /// Signals cancellation (`"graceful_chunk"` | `"abort_stream"`).
    pub fn cancel(&self, mode: &str) -> PyResult<()> {
        let m = parse_cancel_mode(mode)?;
        self.token.cancel(m);
        Ok(())
    }

    /// `True` once cancellation has been requested.
    #[getter]
    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }
}

/// Rollout outcome returned by `Engine.execute`.
#[pyclass(name = "RolloutResult")]
#[derive(Debug)]
pub struct PyRolloutResult {
    /// Owning execution id.
    #[pyo3(get)]
    pub exec_id: u64,
    /// `"completed"` | `"cancelled"`.
    #[pyo3(get)]
    pub status: String,
    /// Chunk size actually used.
    #[pyo3(get)]
    pub chunk_size: usize,
    /// Candidates that completed and were scored.
    #[pyo3(get)]
    pub completed_candidates: usize,
    /// FP32 score per candidate (`None` for unrun candidates).
    #[pyo3(get)]
    pub scores: Vec<Option<f32>>,
    /// Optional uncertainty per candidate.
    #[pyo3(get)]
    pub uncertainties: Vec<Option<f32>>,
    /// Peak ledger-accounted bytes.
    #[pyo3(get)]
    pub peak_accounted_bytes: u64,
    /// Host-copy bytes observed (should be 0 under `DeviceOnly`).
    #[pyo3(get)]
    pub host_copy_bytes: u64,
    /// Host syncs observed.
    #[pyo3(get)]
    pub host_sync_ops: u32,
    /// Per-candidate step calls issued.
    #[pyo3(get)]
    pub step_calls: u64,
    /// `True` when all reserved bytes returned to baseline (M4).
    #[pyo3(get)]
    pub zero_leak: bool,
}

fn parse_cancel_mode(mode: &str) -> PyResult<CancelMode> {
    match mode {
        "graceful_chunk" => Ok(CancelMode::GracefulChunk),
        "abort_stream" | "abort_step" => Ok(CancelMode::AbortStep),
        other => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unknown cancel mode {other:?}; expected 'graceful_chunk' or 'abort_stream'"
        ))),
    }
}

fn parse_transfer_policy(dict: Option<&Bound<'_, PyDict>>) -> PyResult<TransferPolicy> {
    match dict {
        None => Ok(TransferPolicy::DeviceOnly),
        Some(d) => {
            let mode: String = d
                .get_item("mode")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_else(|| "device_only".to_string());
            match mode.as_str() {
                "device_only" => Ok(TransferPolicy::DeviceOnly),
                "allow_staged_copy" => {
                    let max_bytes: u64 = d
                        .get_item("max_bytes")?
                        .ok_or_else(|| {
                            PyErr::new::<pyo3::exceptions::PyValueError, _>(
                                "allow_staged_copy requires 'max_bytes'",
                            )
                        })?
                        .extract()?;
                    Ok(TransferPolicy::AllowStagedCopy { max_bytes })
                }
                other => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "unknown transfer policy {other:?}"
                ))),
            }
        }
    }
}

/// The BranchRT rollout engine.
///
/// All blocking entry points release the GIL (`py.allow_threads`), so
/// concurrent Python threads may call `cancel` while `execute` runs.
#[pyclass(name = "Engine")]
pub struct PyEngine {
    // Mutex: `Engine` is `!Sync` (token registry is `BTreeMap`); pyclass
    // requires `Send`, and the lock serializes engine calls — acceptable for
    // the single-stream v0.2 executor.
    inner: Mutex<EngineInner<MockAdapter>>,
}

#[pymethods]
impl PyEngine {
    /// Creates an engine on the mock in-process backend.
    ///
    /// `budget_bytes` / `safety_margin_bytes` configure the five-bucket
    /// admission ledger. `arch` is `"gb10_sm121"`, `"l40s_sm89"`,
    /// `"h200_sm90"`, or `"gh200_sm90"`.
    #[new]
    #[pyo3(signature = (budget_bytes, safety_margin_bytes = 0, arch = "gb10_sm121", model_id = "mock-v0"))]
    fn new(
        budget_bytes: u64,
        safety_margin_bytes: u64,
        arch: &str,
        model_id: &str,
    ) -> PyResult<Self> {
        let arch = parse_arch(arch)?;
        let ledger = MemoryLedgerConfig::new(arch, budget_bytes, safety_margin_bytes, None)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        let adapter = MockAdapterFactory::default()
            .build(model_id)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(Self {
            inner: Mutex::new(EngineInner::new(adapter, ledger)),
        })
    }

    /// Model handle for the bound adapter.
    pub fn model_handle(&self) -> PyModelHandle {
        PyModelHandle {
            model_id: self
                .inner
                .lock()
                .expect("engine mutex")
                .model_id()
                .as_str()
                .to_string(),
        }
    }

    /// Encodes `obs` (list of `(name, dtype_str, shape)` tuples) into an
    /// immutable root state. GIL released around the call.
    pub fn create_state(
        &self,
        py: Python<'_>,
        obs: Vec<(String, String, Vec<usize>)>,
    ) -> PyResult<PyStateHandle> {
        let specs = parse_obs_specs(obs)?;
        // Lock *inside* the Ungil closure: `MutexGuard` is !Send and cannot
        // be held across `allow_threads`.
        let inner = &self.inner;
        let h = py.allow_threads(move || inner.lock().expect("engine mutex").create_state(&specs));
        py_err(py, h).map(PyStateHandle::from_core)
    }

    /// Forks `parent` into `n_branches` child state handles.
    pub fn fork_state(
        &self,
        py: Python<'_>,
        parent: &PyStateHandle,
        n_branches: usize,
    ) -> PyResult<Vec<PyStateHandle>> {
        let h = parent.to_core();
        let inner = &self.inner;
        let out = py.allow_threads(move || {
            inner
                .lock()
                .expect("engine mutex")
                .fork_state(&h, n_branches)
        });
        py_err(py, out).map(|v| v.into_iter().map(PyStateHandle::from_core).collect())
    }

    /// Releases a state handle; stale handles raise `BranchError`
    /// (`code == "handle_expired"`).
    pub fn release_state(&self, py: Python<'_>, handle: &PyStateHandle) -> PyResult<()> {
        let h = handle.to_core();
        let inner = &self.inner;
        py_err(
            py,
            py.allow_threads(move || inner.lock().expect("engine mutex").release_state(&h)),
        )
    }

    /// Creates a caller-held cancellation token, pre-bound to the exec id the
    /// next `execute` call will be assigned.
    pub fn new_token(&self) -> PyExecToken {
        let inner = self.inner.lock().expect("engine mutex");
        PyExecToken {
            exec_id: Some(inner.next_exec_id().get()),
            token: inner.new_token(),
        }
    }

    /// ExecId the next `execute` call will be assigned.
    pub fn next_exec_id(&self) -> u64 {
        self.inner
            .lock()
            .expect("engine mutex")
            .next_exec_id()
            .get()
    }

    /// Requests cancellation of `exec_id`; `False` if unknown/finished.
    pub fn cancel(&self, exec_id: u64, mode: &str) -> PyResult<bool> {
        let m = parse_cancel_mode(mode)?;
        Ok(self
            .inner
            .lock()
            .expect("engine mutex")
            .cancel(ExecId::new(exec_id), m))
    }

    /// Executes a chunked rollout. **Blocks until completion** (or
    /// cancellation) with the GIL released — call `cancel` from another
    /// thread, or pre-cancel `token` for the deterministic partial path.
    ///
    /// `request` keys: `num_candidates`, `horizon`, `action_repeat`,
    /// `chunk_size` (optional), `seed`, `storage_dtype` (`"f32"|"f16"|...`),
    /// `max_step_calls` (optional), `transfer_policy` (dict, optional),
    /// `obs` (list of `(name, dtype, shape)`).
    #[pyo3(signature = (request, token = None))]
    pub fn execute(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyDict>,
        token: Option<&PyExecToken>,
    ) -> PyResult<PyRolloutResult> {
        let req = build_request(request)?;
        let tok = token.map(|t| t.token.clone()).unwrap_or_default();
        let inner = &self.inner;
        let res = py.allow_threads(move || inner.lock().expect("engine mutex").execute(&req, &tok));
        match res {
            Ok(r) => Ok(execution_result_to_py(r)),
            Err(e) => Err(to_py_err(py, &e)),
        }
    }
}

/// Rollout engine backed by a Python world-model adapter (`PyCallbackAdapter`).
///
/// Enforces Invariant D4 structurally: every blocking entry point releases the
/// GIL via `py.allow_threads`, while Python callbacks re-acquire the GIL inside
/// `PyCallbackAdapter`. `cancel` reads a separate `tokens` map so it never
/// blocks on the engine mutex while `execute` is in flight.
#[pyclass(name = "CallbackEngine")]
pub struct PyCallbackEngine {
    inner: Mutex<EngineInner<PyCallbackAdapter>>,
    tokens: Arc<Mutex<BTreeMap<ExecId, CancellationToken>>>,
}

#[pymethods]
impl PyCallbackEngine {
    /// Creates an engine driving `adapter` under the five-bucket ledger.
    #[new]
    #[pyo3(signature = (
        adapter,
        budget_bytes,
        safety_margin_bytes = 0,
        arch = "gb10_sm121",
        model_id = None,
        fixed_bytes = 0,
        per_candidate_bytes = 4096,
        action_dim = 1,
        host_sync_ops_per_step = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        adapter: Py<PyAny>,
        budget_bytes: u64,
        safety_margin_bytes: u64,
        arch: &str,
        model_id: Option<&str>,
        fixed_bytes: u64,
        per_candidate_bytes: u64,
        action_dim: usize,
        host_sync_ops_per_step: u32,
    ) -> PyResult<Self> {
        let arch = parse_arch(arch)?;
        let ledger = MemoryLedgerConfig::new(arch, budget_bytes, safety_margin_bytes, None)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        let resolved_model_id = match model_id {
            Some(id) => id.to_string(),
            None => adapter
                .bind(py)
                .getattr("model_id")
                .ok()
                .and_then(|v| v.extract::<String>().ok())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "python-callback".to_string()),
        };
        let cb_adapter = py_err(
            py,
            PyCallbackAdapter::new(
                resolved_model_id,
                adapter,
                Some(fixed_bytes),
                Some(per_candidate_bytes),
                Some(action_dim),
                Some(host_sync_ops_per_step),
            ),
        )?;
        Ok(Self {
            inner: Mutex::new(EngineInner::new(cb_adapter, ledger)),
            tokens: Arc::new(Mutex::new(BTreeMap::new())),
        })
    }

    /// Model handle for the bound Python callback adapter.
    pub fn model_handle(&self, py: Python<'_>) -> PyModelHandle {
        let inner = &self.inner;
        let model_id = py.allow_threads(move || {
            inner
                .lock()
                .expect("callback engine mutex")
                .model_id()
                .as_str()
                .to_string()
        });
        PyModelHandle { model_id }
    }

    /// Encodes `obs` (list of `(name, dtype_str, shape)` tuples) via
    /// `adapter.encode`. GIL released around engine lock.
    pub fn create_state(
        &self,
        py: Python<'_>,
        obs: Vec<(String, String, Vec<usize>)>,
    ) -> PyResult<PyStateHandle> {
        let specs = parse_obs_specs(obs)?;
        let inner = &self.inner;
        let h = py.allow_threads(move || {
            inner
                .lock()
                .expect("callback engine mutex")
                .create_state(&specs)
        });
        py_err(py, h).map(PyStateHandle::from_core)
    }

    /// Forks `parent` into `n_branches` child state handles via
    /// `adapter.fork_meta`.
    pub fn fork_state(
        &self,
        py: Python<'_>,
        parent: &PyStateHandle,
        n_branches: usize,
    ) -> PyResult<Vec<PyStateHandle>> {
        let h = parent.to_core();
        let inner = &self.inner;
        let out = py.allow_threads(move || {
            inner
                .lock()
                .expect("callback engine mutex")
                .fork_state(&h, n_branches)
        });
        py_err(py, out).map(|v| v.into_iter().map(PyStateHandle::from_core).collect())
    }

    /// Releases a state handle; stale handles raise `BranchError`
    /// (`code == "handle_expired"`).
    pub fn release_state(&self, py: Python<'_>, handle: &PyStateHandle) -> PyResult<()> {
        let h = handle.to_core();
        let inner = &self.inner;
        py_err(
            py,
            py.allow_threads(move || {
                inner
                    .lock()
                    .expect("callback engine mutex")
                    .release_state(&h)
            }),
        )
    }

    /// Creates a caller-held cancellation token, pre-bound to the exec id the
    /// next `execute` call will be assigned.
    pub fn new_token(&self, py: Python<'_>) -> PyExecToken {
        let inner = &self.inner;
        let (exec_id, token) = py.allow_threads(move || {
            let guard = inner.lock().expect("callback engine mutex");
            (guard.next_exec_id().get(), guard.new_token())
        });
        PyExecToken {
            exec_id: Some(exec_id),
            token,
        }
    }

    /// ExecId the next `execute` call will be assigned.
    pub fn next_exec_id(&self, py: Python<'_>) -> u64 {
        let inner = &self.inner;
        py.allow_threads(move || {
            inner
                .lock()
                .expect("callback engine mutex")
                .next_exec_id()
                .get()
        })
    }

    /// Requests cancellation of `exec_id`; `False` if unknown/finished.
    ///
    /// Reads only the separate `tokens` map so it never blocks on the engine
    /// mutex while `execute` is running (Invariant D4).
    pub fn cancel(&self, exec_id: u64, mode: &str) -> PyResult<bool> {
        let m = parse_cancel_mode(mode)?;
        let map = self.tokens.lock().expect("tokens mutex");
        match map.get(&ExecId::new(exec_id)) {
            Some(t) => {
                t.cancel(m);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Executes a chunked rollout against the Python callback adapter with
    /// the GIL released around Rust orchestration.
    #[pyo3(signature = (request, token = None))]
    pub fn execute(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyDict>,
        token: Option<&PyExecToken>,
    ) -> PyResult<PyRolloutResult> {
        let req = build_request(request)?;
        let tok = token.map(|t| t.token.clone()).unwrap_or_default();
        let inner = &self.inner;
        let tokens = &self.tokens;
        let res = py.allow_threads(move || {
            let mut guard = inner.lock().expect("callback engine mutex");
            let predicted = guard.next_exec_id();
            {
                let mut map = tokens.lock().expect("tokens mutex");
                map.insert(predicted, tok.clone());
            }
            let out = guard.execute(&req, &tok);
            {
                let mut map = tokens.lock().expect("tokens mutex");
                map.remove(&predicted);
            }
            out
        });
        match res {
            Ok(r) => Ok(execution_result_to_py(r)),
            Err(e) => Err(to_py_err(py, &e)),
        }
    }
}

fn execution_result_to_py<M>(r: ExecutionResult<M>) -> PyRolloutResult {
    PyRolloutResult {
        exec_id: r.exec_id.get(),
        status: match r.status {
            ExecutionStatus::Completed => "completed",
            ExecutionStatus::Cancelled => "cancelled",
        }
        .to_string(),
        chunk_size: r.chunk_size,
        completed_candidates: r.completed_candidates,
        scores: r.scores,
        uncertainties: r.uncertainties,
        peak_accounted_bytes: r.peak_accounted_bytes,
        host_copy_bytes: r.host_copy_bytes,
        host_sync_ops: r.host_sync_ops,
        step_calls: r.step_calls,
        zero_leak: r.zero_leak,
    }
}

fn parse_obs_specs(obs: Vec<(String, String, Vec<usize>)>) -> PyResult<Vec<TensorSpec>> {
    obs.into_iter()
        .map(|(name, dtype, shape)| {
            parse_dtype_str(&dtype).map(|dt| TensorSpec::new(name, dt, shape))
        })
        .collect()
}

fn parse_arch(s: &str) -> PyResult<branchrt_core::DeviceArch> {
    match s {
        "gb10_sm121" => Ok(branchrt_core::DeviceArch::Gb10Sm121),
        "l40s_sm89" => Ok(branchrt_core::DeviceArch::L40sSm89),
        "h200_sm90" => Ok(branchrt_core::DeviceArch::H200Sm90),
        "gh200_sm90" => Ok(branchrt_core::DeviceArch::Gh200Sm90),
        other => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unknown arch {other:?}"
        ))),
    }
}

fn parse_dtype_str(s: &str) -> PyResult<DType> {
    match s.to_ascii_lowercase().as_str() {
        "f64" | "float64" => Ok(DType::F64),
        "f32" | "float32" => Ok(DType::F32),
        "tf32" => Ok(DType::Tf32),
        "bf16" | "bfloat16" => Ok(DType::Bf16),
        "f16" | "float16" | "half" => Ok(DType::F16),
        "i64" | "int64" => Ok(DType::I64),
        "i32" | "int32" => Ok(DType::I32),
        "i16" | "int16" => Ok(DType::I16),
        "i8" | "int8" => Ok(DType::I8),
        "u8" | "uint8" => Ok(DType::U8),
        "bool" => Ok(DType::Bool),
        other => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unsupported dtype string {other:?}"
        ))),
    }
}

fn build_request(d: &Bound<'_, PyDict>) -> PyResult<ExecutionRequest> {
    let get = |k: &str| -> PyResult<Option<Bound<'_, PyAny>>> { d.get_item(k) };
    let num_candidates: usize = get("num_candidates")?
        .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("num_candidates"))?
        .extract()?;
    let horizon: usize = get("horizon")?
        .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("horizon"))?
        .extract()?;
    let action_repeat: usize = get("action_repeat")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(1);
    let chunk_size: Option<usize> = get("chunk_size")?.map(|v| v.extract()).transpose()?;
    let seed: u64 = get("seed")?.map(|v| v.extract()).transpose()?.unwrap_or(0);
    let storage = get("storage_dtype")?
        .map(|v| v.extract::<String>())
        .transpose()?
        .unwrap_or_else(|| "f32".to_string());
    let max_step_calls: Option<u64> = get("max_step_calls")?.map(|v| v.extract()).transpose()?;
    let policy = match get("transfer_policy")? {
        Some(v) => parse_transfer_policy(Some(v.downcast::<PyDict>().map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>("transfer_policy must be a dict")
        })?))?,
        None => TransferPolicy::DeviceOnly,
    };
    let obs: Vec<(String, String, Vec<usize>)> = get("obs")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let obs_specs = parse_obs_specs(obs)?;
    let goal_id: String = get("goal_id")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_else(|| "py_goal".to_string());
    let objective_str: String = get("objective")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_else(|| "mean_neg_l1".to_string());
    let objective = match objective_str.as_str() {
        "mean_neg_l1" => ObjectiveSpec::MeanNegL1 { view_weights: None },
        "neg_mse_last_step" => ObjectiveSpec::NegMseLastStep,
        "counterfactual_contrast" => ObjectiveSpec::CounterfactualContrast,
        "weighted_return" => ObjectiveSpec::WeightedReturn {
            gamma: 0.99,
            uncertainty_penalty: 0.0,
        },
        other => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "unknown objective {other:?}"
            )));
        }
    };
    let precision = PrecisionPolicy::with_fp32_accum(parse_dtype_str(&storage)?);
    Ok(ExecutionRequest {
        obs_specs,
        num_candidates,
        horizon,
        action_repeat,
        chunk_size,
        precision,
        transfer_policy: policy,
        retention_policy: RetentionPolicy::FinalOnly,
        seed,
        goal: GoalSpec {
            goal_id,
            target_steps: None,
            layout: TensorSpec::new("goal", precision.storage_dtype, vec![1]),
        },
        objective,
        max_step_calls,
    })
}

/// Validates a DLPack import descriptor (`dict`) against an expectation.
///
/// `desc` keys: `device_code`, `device_id`, `dtype_code`, `dtype_bits`,
/// `shape`, `strides` (optional), `byte_offset`, `alignment`,
/// `read_only` (optional). `expect` keys: `device_code`, `device_id`,
/// `dtype_code`, `dtype_bits`, `min_alignment` (optional).
///
/// Raises `branchrt.BranchError` (`code == "shape_or_stride_mismatch"` or
/// `"backend_unavailable"`) on any deviation — never a silent fixup.
#[pyfunction]
fn validate_dlpack_import(
    py: Python<'_>,
    desc: &Bound<'_, PyDict>,
    expect: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let i64v = |d: &Bound<'_, PyDict>, k: &str| -> PyResult<i64> {
        d.get_item(k)?
            .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>(k.to_string()))?
            .extract()
    };
    let import = DlpackImport {
        device_code: i64v(desc, "device_code")? as i32,
        device_id: i64v(desc, "device_id")? as i32,
        dtype: py_err(
            py,
            parse_dtype(
                i64v(desc, "dtype_code")? as i32,
                i64v(desc, "dtype_bits")? as u16,
            ),
        )?,
        shape: desc
            .get_item("shape")?
            .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyKeyError, _>("shape"))?
            .extract()?,
        strides: desc
            .get_item("strides")?
            .map(|v| v.extract::<Option<Vec<i64>>>())
            .transpose()?
            .flatten(),
        byte_offset: desc
            .get_item("byte_offset")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0),
        alignment: desc
            .get_item("alignment")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0),
        read_only: desc
            .get_item("read_only")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(false),
    };
    let expectation = ImportExpectation {
        device: py_err(
            py,
            branchrt_arena::dlpack::DlDeviceType::from_code(i64v(expect, "device_code")? as i32),
        )?,
        device_id: i64v(expect, "device_id")? as i32,
        dtype: py_err(
            py,
            parse_dtype(
                i64v(expect, "dtype_code")? as i32,
                i64v(expect, "dtype_bits")? as u16,
            ),
        )?,
        min_alignment: expect
            .get_item("min_alignment")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0),
    };
    py_err(py, import.validate(&expectation).map(|_| ()))
}

/// Returns the list of stable error codes this module can raise.
#[pyfunction]
fn error_codes() -> Vec<&'static str> {
    use branchrt_core::ErrorCode::*;
    [
        InsufficientMemoryBudget,
        UnexpectedHostCopy,
        SnapshotUnsupported,
        IncompatibleEmbodiment,
        ShapeOrStrideMismatch,
        BudgetExceeded,
        DeterminismCheckFailed,
        HandleExpired,
        Cancelled,
        BackendUnavailable,
        InvalidConfig,
    ]
    .iter()
    .map(|c| c.as_str())
    .collect()
}

/// The `branchrt._native` extension module.
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("BranchError", m.py().get_type::<BranchErrorPy>())?;
    m.add_class::<PyEngine>()?;
    m.add_class::<PyCallbackEngine>()?;
    m.add_class::<PyModelHandle>()?;
    m.add_class::<PyStateHandle>()?;
    m.add_class::<PyRolloutResult>()?;
    m.add_class::<PyExecToken>()?;
    m.add_function(wrap_pyfunction!(validate_dlpack_import, m)?)?;
    m.add_function(wrap_pyfunction!(
        crate::dlpack_capsule::py_capsule::inspect_dlpack_capsule,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::dlpack_capsule::py_capsule::validate_dlpack_capsule,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::dlpack_capsule::py_capsule::cuda_dlpack_available_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(error_codes, m)?)?;
    Ok(())
}
