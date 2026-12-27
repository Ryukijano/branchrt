//! Thin binary entry point: runs the `kv_gather_rs` self-test + micro-benchmark.
//! All kernels and host API live in `src/lib.rs`.

fn main() {
    if let Err(e) = kv_gather_rs::selftest() {
        eprintln!("SELFTEST FAILED: {e}");
        std::process::exit(1);
    }
}
