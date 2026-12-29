use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/mpi_shim.c");
    println!("cargo:rerun-if-env-changed=VLAB_MPICC");
    println!("cargo:rerun-if-env-changed=MPICC");
    println!("cargo:rerun-if-env-changed=MPI_LIB_DIR");

    if env::var_os("CARGO_FEATURE_MPI").is_none() {
        return;
    }

    let mpicc = find_mpicc();
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj = out_dir.join("mpi_shim.o");
    let archive = out_dir.join("libvlab_mpi_shim.a");

    let status = Command::new(&mpicc)
        .args(["-O2", "-fPIC", "-std=c11", "-Wall", "-Wextra", "-c", "src/mpi_shim.c", "-o"])
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| {
            panic!("failed to execute `{}` while compiling src/mpi_shim.c: {e}", mpicc.display())
        });
    assert!(
        status.success(),
        "`{}` failed to compile src/mpi_shim.c (status {status})",
        mpicc.display()
    );

    let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let status = Command::new(&ar)
        .args(["rcs"])
        .arg(&archive)
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run ar: {e}"));
    assert!(status.success(), "ar failed to create {}", archive.display());

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=vlab_mpi_shim");

    let link_tokens = query_mpi_link_tokens(&mpicc);
    emit_link_flags(&link_tokens);
}

fn find_mpicc() -> PathBuf {
    for var in ["VLAB_MPICC", "MPICC"] {
        if let Some(val) = env::var_os(var)
            && !val.is_empty()
        {
            return PathBuf::from(val);
        }
    }
    let candidates = ["mpicc", "/opt/homebrew/bin/mpicc", "/usr/local/bin/mpicc"];
    for cand in candidates {
        if Command::new(cand).arg("--version").output().is_ok() {
            return PathBuf::from(cand);
        }
    }
    panic!(
        "MPI feature enabled (`--features mpi`), but `mpicc` was not found. \
         Install OpenMPI or MPICH (e.g. `brew install open-mpi` on macOS, \
         `apt install libopenmpi-dev` on Debian/Ubuntu) or set `MPICC`."
    );
}

fn query_mpi_link_tokens(mpicc: &Path) -> Vec<String> {
    // 1. OpenMPI: `mpicc --showme:link`
    if let Ok(out) = Command::new(mpicc).arg("--showme:link").output()
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        let tokens: Vec<String> = text.split_whitespace().map(ToString::to_string).collect();
        if !tokens.is_empty() {
            return tokens;
        }
    }
    // 2. MPICH / Intel MPI / MVAPICH: `mpicc -show`
    if let Ok(out) = Command::new(mpicc).arg("-show").output()
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        let tokens: Vec<String> = text.split_whitespace().map(ToString::to_string).collect();
        if !tokens.is_empty() {
            return tokens;
        }
    }
    // 3. Fallback: pkg-config
    for pkg in ["ompi", "mpich"] {
        if let Ok(out) = Command::new("pkg-config").args(["--libs", pkg]).output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            let tokens: Vec<String> = text.split_whitespace().map(ToString::to_string).collect();
            if !tokens.is_empty() {
                return tokens;
            }
        }
    }
    // 4. Last resort: assume `-lmpi` on default linker path (plus optional MPI_LIB_DIR).
    let mut fallback = Vec::new();
    if let Ok(dir) = env::var("MPI_LIB_DIR")
        && !dir.is_empty()
    {
        fallback.push(format!("-L{dir}"));
    }
    fallback.push("-lmpi".into());
    fallback
}

fn emit_link_flags(tokens: &[String]) {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let mut saw_mpi_lib = false;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = &tokens[i];
        if let Some(dir) = tok.strip_prefix("-L") {
            let path = if dir.is_empty() && i + 1 < tokens.len() {
                i += 1;
                &tokens[i]
            } else {
                dir
            };
            if !path.is_empty() {
                println!("cargo:rustc-link-search=native={path}");
                if target_os == "macos" || target_os == "linux" {
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{path}");
                }
            }
        } else if let Some(lib) = tok.strip_prefix("-l") {
            let name = if lib.is_empty() && i + 1 < tokens.len() {
                i += 1;
                &tokens[i]
            } else {
                lib
            };
            if !name.is_empty() {
                if name.contains("mpi") {
                    saw_mpi_lib = true;
                }
                println!("cargo:rustc-link-lib={name}");
            }
        } else if tok == "-framework" && i + 1 < tokens.len() {
            i += 1;
            println!("cargo:rustc-link-lib=framework={}", tokens[i]);
        } else if tok.starts_with("-Wl,") {
            println!("cargo:rustc-link-arg={tok}");
        }
        i += 1;
    }
    if !saw_mpi_lib {
        println!("cargo:rustc-link-lib=mpi");
    }
}
