//! Build script for `branchrt-cuda-sys`.
//!
//! Zero external crates.io dependencies: when `--features cuda` is enabled and
//! CUDA headers/libraries exist, invokes the host C compiler (`cc`) and `ar` to
//! compile `csrc/branchrt_cuda_shim.c` against the installed `<cuda.h>` and
//! `<cuda_runtime.h>`. Otherwise leaves `cfg(has_cuda)` unset so the crate
//! compiles cleanly as an unavailable stub on Windows/non-CUDA hosts.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_cuda)");
    println!("cargo::rerun-if-changed=csrc/branchrt_cuda_shim.h");
    println!("cargo::rerun-if-changed=csrc/branchrt_cuda_shim.c");
    println!("cargo::rerun-if-env-changed=CUDA_HOME");
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    println!("cargo::rerun-if-env-changed=CC");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let Some(cuda_root) = find_cuda_root() else {
        println!("cargo::warning=branchrt-cuda-sys: CUDA headers/libcudart not found; building unavailable stub");
        return;
    };
    let include_dir = cuda_root.join("include");
    let lib64_dir = cuda_root.join("lib64");
    let driver_lib_dir = find_driver_lib_dir(&lib64_dir);
    let Some(driver_dir) = driver_lib_dir else {
        println!(
            "cargo::warning=branchrt-cuda-sys: libcuda.so not found; building unavailable stub"
        );
        return;
    };

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let obj_path = out_dir.join("branchrt_cuda_shim.o");
    let lib_path = out_dir.join("libbranchrt_cuda_shim.a");

    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let status = Command::new(&cc)
        .arg("-c")
        .arg("-O2")
        .arg("-fPIC")
        .arg("-std=c11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg(format!("-I{}", include_dir.display()))
        .arg("-Icsrc")
        .arg("csrc/branchrt_cuda_shim.c")
        .arg("-o")
        .arg(&obj_path)
        .status();

    match status {
        Ok(s) if s.success() => {}
        Ok(s) => panic!("branchrt-cuda-sys: C compiler `{cc}` exited with {s}"),
        Err(e) => {
            println!("cargo::warning=branchrt-cuda-sys: failed to launch `{cc}` ({e}); building unavailable stub");
            return;
        }
    }

    if lib_path.exists() {
        let _ = std::fs::remove_file(&lib_path);
    }
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let ar_status = Command::new(&ar)
        .arg("rcs")
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("branchrt-cuda-sys: failed to launch `{ar}`: {e}"));
    assert!(
        ar_status.success(),
        "branchrt-cuda-sys: `{ar}` failed with {ar_status}"
    );

    println!("cargo::rustc-cfg=has_cuda");
    println!("cargo::rustc-link-search=native={}", out_dir.display());
    println!("cargo::rustc-link-lib=static=branchrt_cuda_shim");
    println!("cargo::rustc-link-search=native={}", lib64_dir.display());
    if driver_dir != lib64_dir {
        println!("cargo::rustc-link-search=native={}", driver_dir.display());
    }
    println!("cargo::rustc-link-lib=dylib=cudart");
    println!("cargo::rustc-link-lib=dylib=cuda");
    // Embed runtime search path for libcudart so cargo test runs without LD_LIBRARY_PATH.
    if cfg!(target_os = "linux") {
        println!("cargo::rustc-link-arg=-Wl,-rpath,{}", lib64_dir.display());
    }
    println!("cargo::metadata=shim_dir={}", out_dir.display());
    println!("cargo::metadata=cuda_lib64={}", lib64_dir.display());
}

fn find_cuda_root() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(val) = env::var_os(var) {
            candidates.push(PathBuf::from(val));
        }
    }
    candidates.push(PathBuf::from("/usr/local/cuda-13.0"));
    candidates.push(PathBuf::from("/usr/local/cuda"));

    candidates.into_iter().find(|root| {
        root.join("include/cuda.h").is_file()
            && root.join("include/cuda_runtime.h").is_file()
            && root.join("lib64").is_dir()
            && has_cudart(&root.join("lib64"))
    })
}

fn has_cudart(lib64: &Path) -> bool {
    lib64.join("libcudart.so").exists() || lib64.join("libcudart.so.13").exists()
}

fn find_driver_lib_dir(lib64: &Path) -> Option<PathBuf> {
    let candidates = [
        PathBuf::from("/lib/aarch64-linux-gnu"),
        PathBuf::from("/usr/lib/aarch64-linux-gnu"),
        PathBuf::from("/lib/x86_64-linux-gnu"),
        PathBuf::from("/usr/lib/x86_64-linux-gnu"),
        lib64.to_path_buf(),
        lib64.join("stubs"),
    ];
    candidates
        .into_iter()
        .find(|dir| dir.join("libcuda.so").exists() || dir.join("libcuda.so.1").exists())
}
