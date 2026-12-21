use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("fd_mldsa44.o");
    let lib_path = out_dir.join("libfd_mldsa44.a");

    println!("cargo:rerun-if-changed=include/fd_mldsa44.h");
    println!("cargo:rerun-if-changed=src/fd_mldsa44.c");
    println!("cargo:rerun-if-changed=src/fd_mldsa44_params.h");
    println!("cargo:rerun-if-changed=src/fd_keccak_avx512.h");
    println!("cargo:rerun-if-changed=src/fd_ntt_avx512.h");

    let status = Command::new("gcc")
        .args([
            "-std=c11",
            "-O3",
            "-march=native",
            "-mtune=native",
            "-mavx512f",
            "-mavx512dq",
            "-mavx512bw",
            "-mavx512vl",
            "-mavx512vbmi",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Iinclude",
            "-c",
            "src/fd_mldsa44.c",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke gcc");
    assert!(status.success(), "gcc compilation of fd_mldsa44.c failed");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=fd_mldsa44");
}
