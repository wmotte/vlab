use std::{env, path::PathBuf, process::Command};

/// Shared Objective-C / Metal compilation helper included by `vlab-metal` and `vlab-solvers`.
fn compile_metal_bridge(objc_src: &str, metal_src: &str, obj_name: &str, lib_name: &str) {
    println!("cargo:rerun-if-changed={objc_src}");
    println!("cargo:rerun-if-changed={metal_src}");
    if env::var_os("CARGO_FEATURE_METAL").is_none()
        || env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
    {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let arch = match env::var("CARGO_CFG_TARGET_ARCH")
        .expect("Cargo sets CARGO_CFG_TARGET_ARCH")
        .as_str()
    {
        "aarch64" => "arm64",
        "x86_64" => "x86_64",
        arch => panic!("unsupported Metal target {arch}"),
    };
    let object = out.join(obj_name);
    let status = Command::new("xcrun")
        .args(["clang", "-arch", arch, "-O2", "-fobjc-arc", "-c", objc_src, "-o"])
        .arg(&object)
        .status()
        .expect("Xcode Command Line Tools required for Metal");
    assert!(status.success(), "could not build Metal interface {objc_src}");
    let status = Command::new("xcrun")
        .args(["ar", "crs"])
        .arg(out.join(format!("lib{lib_name}.a")))
        .arg(&object)
        .status()
        .expect("ar required for Metal");
    assert!(status.success(), "could not package Metal interface");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static={lib_name}");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
}
