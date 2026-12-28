//! RAII CUDA stream and event primitives.

use std::ffi::c_void;

use crate::error::CudaError;
use crate::ffi;

/// Poll state returned by [`CudaEvent::query`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventStatus {
    /// Work recorded prior to the event is still in flight.
    Pending,
    /// Work recorded prior to the event has completed.
    Complete,
}

/// Owned non-blocking CUDA stream (`cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`).
#[derive(Debug)]
pub struct CudaStream {
    device_id: i32,
    raw: *mut c_void,
    #[cfg_attr(not(has_cuda), allow(dead_code))]
    owned: bool,
}

// SAFETY: CUDA stream handles may be passed between host threads; operations
// serialize via CUDA's stream queue semantics. Destroy runs once in Drop.
unsafe impl Send for CudaStream {}
// SAFETY: Concurrent submission on a `cudaStream_t` is permitted by CUDA runtime.
unsafe impl Sync for CudaStream {}

impl CudaStream {
    /// Creates a new non-blocking CUDA stream on `device_id`.
    pub fn new_non_blocking(device_id: i32) -> Result<Self, CudaError> {
        #[cfg(has_cuda)]
        {
            let mut raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: `out_stream` points to a valid local slot initialized on success.
            let rc = unsafe { ffi::brt_cuda_stream_create_non_blocking(device_id, &mut raw) };
            ffi::check_rt("cudaStreamCreateWithFlags", rc)?;
            Ok(Self {
                device_id,
                raw,
                owned: true,
            })
        }
        #[cfg(not(has_cuda))]
        {
            let _ = device_id;
            Err(ffi::unavailable())
        }
    }

    /// Returns a non-owning handle to the legacy default stream (`0`) on `device_id`.
    #[must_use]
    pub const fn legacy_default(device_id: i32) -> Self {
        Self {
            device_id,
            raw: std::ptr::null_mut(),
            owned: false,
        }
    }

    /// Returns a non-owning handle to CUDA's per-thread default stream.
    ///
    /// `cudaStreamPerThread` is the CUDA runtime handle value `0x2`.
    #[must_use]
    pub fn per_thread_default(device_id: i32) -> Self {
        Self {
            device_id,
            raw: 2_usize as *mut c_void,
            owned: false,
        }
    }

    /// Borrows an externally owned raw CUDA stream handle.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `raw` is a valid `cudaStream_t` (or one
    /// of CUDA's special default-stream handles) on `device_id` for every use
    /// of the returned object. The stream is never destroyed by this wrapper.
    #[must_use]
    pub const unsafe fn borrow_raw(device_id: i32, raw: *mut c_void) -> Self {
        Self {
            device_id,
            raw,
            owned: false,
        }
    }

    /// Device ordinal owning this stream.
    #[must_use]
    pub const fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Raw `cudaStream_t` handle.
    #[must_use]
    pub const fn as_raw(&self) -> *mut c_void {
        self.raw
    }

    /// Blocks the calling host thread until all work queued on this stream completes.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        #[cfg(has_cuda)]
        {
            // SAFETY: `self.raw` is either a valid live owned stream or null (default stream).
            let rc = unsafe { ffi::brt_cuda_stream_synchronize(self.device_id, self.raw) };
            ffi::check_rt("cudaStreamSynchronize", rc)
        }
        #[cfg(not(has_cuda))]
        {
            Err(ffi::unavailable())
        }
    }

    /// Enqueues a stream-side wait on `event` without blocking the host.
    pub fn wait_event(&self, event: &CudaEvent) -> Result<(), CudaError> {
        #[cfg(has_cuda)]
        {
            // SAFETY: Both handles are live CUDA runtime handles for the duration of this call.
            let rc =
                unsafe { ffi::brt_cuda_stream_wait_event(self.device_id, self.raw, event.raw) };
            ffi::check_rt("cudaStreamWaitEvent", rc)
        }
        #[cfg(not(has_cuda))]
        {
            let _ = event;
            Err(ffi::unavailable())
        }
    }

    /// Records `event` on this stream.
    pub fn record(&self, event: &CudaEvent) -> Result<(), CudaError> {
        event.record(self)
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        #[cfg(has_cuda)]
        if self.owned && !self.raw.is_null() {
            // SAFETY: Owned stream is destroyed exactly once in Drop and never exposed by value afterwards.
            let _ = unsafe { ffi::brt_cuda_stream_destroy(self.device_id, self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Result of inserting a producer-to-consumer stream dependency.
///
/// The event is retained in this object so callers may keep it alive as part
/// of an export context. CUDA `cudaStreamWaitEvent` captures the event state
/// when the wait is inserted, but retaining it makes the lifetime explicit
/// and simplifies auditing.
#[derive(Debug)]
pub struct StreamHandoff {
    event: Option<CudaEvent>,
    skipped: bool,
}

impl StreamHandoff {
    /// Returns `true` when producer and consumer were already the same stream.
    #[must_use]
    pub const fn skipped(&self) -> bool {
        self.skipped
    }

    /// Returns `true` when an event was recorded and a device-side wait was inserted.
    #[must_use]
    pub const fn inserted_wait(&self) -> bool {
        self.event.is_some()
    }
}

fn canonical_stream_addr(raw: *mut c_void) -> usize {
    // CUDA accepts both NULL and cudaStreamLegacy (0x1) for the legacy default
    // stream. Canonicalize them so same-stream handoffs remain a no-op.
    match raw as usize {
        0 | 1 => 0,
        other => other,
    }
}

/// Inserts the DLPack producer/consumer stream dependency without blocking the host.
///
/// The producer records an event after all work already queued on
/// `producer_stream`; `consumer_stream` then performs a device-side
/// `cudaStreamWaitEvent`. Stream ownership remains with the caller, matching
/// the Python array-API `__dlpack__(stream=...)` contract. A same-stream
/// handoff is a no-op. Cross-device stream pairs fail closed because BranchRT
/// does not infer peer-access semantics.
pub fn producer_consumer_stream_handoff(
    producer_stream: &CudaStream,
    consumer_stream: &CudaStream,
) -> Result<StreamHandoff, CudaError> {
    if producer_stream.device_id() != consumer_stream.device_id() {
        return Err(CudaError::InvalidArg {
            detail: format!(
                "stream handoff device mismatch: producer={}, consumer={}",
                producer_stream.device_id(),
                consumer_stream.device_id()
            ),
        });
    }
    if canonical_stream_addr(producer_stream.as_raw())
        == canonical_stream_addr(consumer_stream.as_raw())
    {
        return Ok(StreamHandoff {
            event: None,
            skipped: true,
        });
    }
    let event = CudaEvent::new_disable_timing(producer_stream.device_id())?;
    event.record(producer_stream)?;
    consumer_stream.wait_event(&event)?;
    Ok(StreamHandoff {
        event: Some(event),
        skipped: false,
    })
}

/// Parses the CUDA integer values defined for Python-array-API
/// `__dlpack__(stream=...)`:
///
/// - `-1`: consumer explicitly opts out of synchronization (`Ok(None)`),
/// - `1`: legacy default stream,
/// - `2`: per-thread default stream,
/// - `> 2`: borrowed raw `cudaStream_t` integer,
/// - `0`: rejected as ambiguous by the specification.
///
/// # Safety
///
/// For values `> 2`, the caller must guarantee the integer denotes a live
/// consumer-owned `cudaStream_t` on `device_id` and that the stream remains
/// live while the returned non-owning wrapper is used. Values `1` and `2` are
/// CUDA special handles and do not carry this lifetime hazard.
pub unsafe fn parse_dlpack_cuda_stream(
    device_id: i32,
    stream_value: i64,
) -> Result<Option<CudaStream>, CudaError> {
    match stream_value {
        -1 => Ok(None),
        0 => Err(CudaError::InvalidArg {
            detail: "dlpack cuda stream value 0 is ambiguous and forbidden".into(),
        }),
        1 => Ok(Some(CudaStream::legacy_default(device_id))),
        2 => Ok(Some(CudaStream::per_thread_default(device_id))),
        v if v > 2 => {
            let addr = usize::try_from(v).map_err(|_| CudaError::InvalidArg {
                detail: format!("dlpack cuda stream value {v} does not fit usize"),
            })?;
            // SAFETY: caller upholds the borrowed-stream lifetime contract in this fn's docs.
            Ok(Some(unsafe {
                CudaStream::borrow_raw(device_id, addr as *mut c_void)
            }))
        }
        other => Err(CudaError::InvalidArg {
            detail: format!("invalid negative dlpack cuda stream value {other}"),
        }),
    }
}

/// Owned CUDA completion event (`cudaEventCreateWithFlags`).
#[derive(Debug)]
pub struct CudaEvent {
    device_id: i32,
    raw: *mut c_void,
    timing_enabled: bool,
}

// SAFETY: CUDA event handles are thread-safe to query/synchronize and destroyed once in Drop.
unsafe impl Send for CudaEvent {}
// SAFETY: Read-only query/record operations accept shared references per CUDA runtime contract.
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    /// Creates an event with `cudaEventDisableTiming` (lowest overhead for reclamation gates).
    pub fn new_disable_timing(device_id: i32) -> Result<Self, CudaError> {
        Self::create(device_id, true)
    }

    /// Creates an event with timing enabled (`cudaEventDefault`).
    pub fn new_with_timing(device_id: i32) -> Result<Self, CudaError> {
        Self::create(device_id, false)
    }

    fn create(device_id: i32, disable_timing: bool) -> Result<Self, CudaError> {
        #[cfg(has_cuda)]
        {
            let mut raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: `raw` is a valid writable output pointer.
            let rc = unsafe {
                ffi::brt_cuda_event_create(device_id, i32::from(disable_timing), &mut raw)
            };
            ffi::check_rt("cudaEventCreateWithFlags", rc)?;
            Ok(Self {
                device_id,
                raw,
                timing_enabled: !disable_timing,
            })
        }
        #[cfg(not(has_cuda))]
        {
            let _ = (device_id, disable_timing);
            Err(ffi::unavailable())
        }
    }

    /// Device ordinal owning this event.
    #[must_use]
    pub const fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Raw `cudaEvent_t` handle.
    #[must_use]
    pub const fn as_raw(&self) -> *mut c_void {
        self.raw
    }

    /// Records this event after all prior work on `stream`.
    pub fn record(&self, stream: &CudaStream) -> Result<(), CudaError> {
        #[cfg(has_cuda)]
        {
            // SAFETY: Both handles are live CUDA runtime handles; stream may be null (default).
            let rc =
                unsafe { ffi::brt_cuda_event_record(self.device_id, self.raw, stream.as_raw()) };
            ffi::check_rt("cudaEventRecord", rc)
        }
        #[cfg(not(has_cuda))]
        {
            let _ = stream;
            Err(ffi::unavailable())
        }
    }

    /// Non-blocking completion check via `cudaEventQuery`.
    pub fn query(&self) -> Result<EventStatus, CudaError> {
        #[cfg(has_cuda)]
        {
            let mut raw_err = 0_i32;
            // SAFETY: `self.raw` is a valid live event and `raw_err` is writable.
            let status =
                unsafe { ffi::brt_cuda_event_query(self.device_id, self.raw, &mut raw_err) };
            match status {
                0 => Ok(EventStatus::Complete),
                1 => Ok(EventStatus::Pending),
                _ => {
                    ffi::check_rt("cudaEventQuery", raw_err)?;
                    Err(CudaError::Runtime {
                        op: "cudaEventQuery",
                        code: raw_err,
                        message: "unexpected event query failure".into(),
                    })
                }
            }
        }
        #[cfg(not(has_cuda))]
        {
            Err(ffi::unavailable())
        }
    }

    /// Blocks the calling host thread until this event completes (`cudaEventSynchronize`).
    pub fn synchronize(&self) -> Result<(), CudaError> {
        #[cfg(has_cuda)]
        {
            // SAFETY: `self.raw` is a valid live event handle.
            let rc = unsafe { ffi::brt_cuda_event_synchronize(self.device_id, self.raw) };
            ffi::check_rt("cudaEventSynchronize", rc)
        }
        #[cfg(not(has_cuda))]
        {
            Err(ffi::unavailable())
        }
    }

    /// Computes elapsed milliseconds between two timing-enabled completed events.
    pub fn elapsed_ms(&self, end: &Self) -> Result<f32, CudaError> {
        if !self.timing_enabled || !end.timing_enabled {
            return Err(CudaError::InvalidArg {
                detail: "elapsed_ms requires events created with new_with_timing".into(),
            });
        }
        #[cfg(has_cuda)]
        {
            let mut ms = 0.0_f32;
            // SAFETY: Both events are live and timing-enabled; `ms` is writable.
            let rc = unsafe { ffi::brt_cuda_event_elapsed_ms(&mut ms, self.raw, end.raw) };
            ffi::check_rt("cudaEventElapsedTime", rc)?;
            Ok(ms)
        }
        #[cfg(not(has_cuda))]
        {
            let _ = end;
            Err(ffi::unavailable())
        }
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        #[cfg(has_cuda)]
        if !self.raw.is_null() {
            // SAFETY: Event handle is owned and destroyed exactly once in Drop.
            let _ = unsafe { ffi::brt_cuda_event_destroy(self.device_id, self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}
