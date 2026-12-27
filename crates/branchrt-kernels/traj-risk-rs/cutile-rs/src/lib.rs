//! BranchRT K2 Mode A trajectory-risk scoring, ported to Rust with cuTile Rust.
//!
//! - [`device`]: the device kernels.
//! - [`ops`]: argument validation, launches and the tvm-ffi exports.
//!
//! Mirrors `huggingface/kernels-community-rs/activation-cutile` layout.
//! NOTE: scaffold only — blocked on tileiras >= 13.2 (see CARD.md).

mod device;
mod ops;
