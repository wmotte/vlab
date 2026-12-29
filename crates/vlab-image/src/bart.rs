//! Pure-Rust BART (Berkeley Advanced Reconstruction Toolbox) `.cfl` / `.hdr` complex array I/O.
//!
//! BART stores multi-dimensional complex single-precision arrays as a pair of files:
//! - `<base>.hdr`: ASCII text `# Dimensions\nd0 d1 ... d15\n`
//! - `<base>.cfl`: raw little-endian interleaved `[re_f32, im_f32]` samples in column-major order.

use std::fs;
use std::path::{Path, PathBuf};
use vlab_primitives::error::{Error, Kind};

const BART_DIMS: usize = 16;

fn bart_pair(base: &Path) -> (PathBuf, PathBuf) {
    let s = base.to_string_lossy();
    let stem = s.strip_suffix(".cfl").or_else(|| s.strip_suffix(".hdr")).unwrap_or(&s);
    (PathBuf::from(format!("{stem}.hdr")), PathBuf::from(format!("{stem}.cfl")))
}

/// Write a multi-dimensional complex array to `<base>.hdr` and `<base>.cfl`.
pub fn write_bart(base: &Path, dims: &[usize], data: &[[f64; 2]]) -> Result<(), Error> {
    if dims.is_empty() || dims.len() > BART_DIMS {
        return Err(Kind::Usage.error(format!("BART requires 1..={BART_DIMS} dimensions")));
    }
    let count = dims
        .iter()
        .try_fold(1usize, |acc, &d| if d == 0 { None } else { acc.checked_mul(d) })
        .ok_or_else(|| Kind::Usage.error("invalid or overflowing BART dimensions"))?;
    if data.len() != count {
        return Err(Kind::Usage.error(format!(
            "BART data length {} does not match dims {dims:?} (product {count})",
            data.len()
        )));
    }
    let mut padded = [1usize; BART_DIMS];
    padded[..dims.len()].copy_from_slice(dims);
    let dim_line = padded.iter().map(ToString::to_string).collect::<Vec<_>>().join(" ");
    let hdr_text = format!("# Dimensions\n{dim_line}\n");

    let mut cfl = Vec::with_capacity(count * 8);
    for &[re, im] in data {
        cfl.extend_from_slice(&(re as f32).to_le_bytes());
        cfl.extend_from_slice(&(im as f32).to_le_bytes());
    }
    let (hdr_path, cfl_path) = bart_pair(base);
    fs::write(&hdr_path, hdr_text)
        .map_err(|e| Kind::File.error(format!("failed to write {}: {e}", hdr_path.display())))?;
    fs::write(&cfl_path, cfl)
        .map_err(|e| Kind::File.error(format!("failed to write {}: {e}", cfl_path.display())))
}

/// Read a BART `.hdr` / `.cfl` complex array pair, returning `(dims_16, data)`.
pub fn read_bart(base: &Path) -> Result<([usize; BART_DIMS], Vec<[f64; 2]>), Error> {
    let (hdr_path, cfl_path) = bart_pair(base);
    let hdr = fs::read_to_string(&hdr_path)
        .map_err(|e| Kind::File.error(format!("failed to read {}: {e}", hdr_path.display())))?;
    let mut dims_line = None;
    let mut expect_dims = false;
    for line in hdr.lines() {
        let t = line.trim();
        if t.starts_with("# Dimensions") {
            expect_dims = true;
            continue;
        }
        if expect_dims && !t.is_empty() && !t.starts_with('#') {
            dims_line = Some(t);
            break;
        }
    }
    let raw = dims_line.ok_or_else(|| Kind::File.error("missing `# Dimensions` in BART .hdr"))?;
    let parsed: Vec<usize> = raw
        .split_whitespace()
        .map(|s| s.parse::<usize>().map_err(|_| Kind::File.error(format!("bad BART dim '{s}'"))))
        .collect::<Result<_, _>>()?;
    if parsed.is_empty() || parsed.len() > BART_DIMS {
        return Err(Kind::File.error(format!("invalid BART dimension count {}", parsed.len())));
    }
    let mut dims = [1usize; BART_DIMS];
    dims[..parsed.len()].copy_from_slice(&parsed);
    let count = dims
        .iter()
        .try_fold(1usize, |acc, &d| if d == 0 { None } else { acc.checked_mul(d) })
        .ok_or_else(|| Kind::File.error("invalid or overflowing BART dimensions"))?;
    let cfl = fs::read(&cfl_path)
        .map_err(|e| Kind::File.error(format!("failed to read {}: {e}", cfl_path.display())))?;
    let want_bytes = count.checked_mul(8).ok_or_else(|| Kind::File.error("BART size overflow"))?;
    if cfl.len() != want_bytes {
        return Err(Kind::File.error(format!(
            "BART .cfl size mismatch: expected {want_bytes} bytes, got {}",
            cfl.len()
        )));
    }
    let mut out = Vec::with_capacity(count);
    for chunk in cfl.as_chunks::<8>().0 {
        let re = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let im = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
        out.push([f64::from(re), f64::from(im)]);
    }
    Ok((dims, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bart_roundtrip_and_error_checks() {
        let dir = std::env::temp_dir().join(format!("vlab_bart_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let base = dir.join("kspace");
        let data: Vec<[f64; 2]> = (0..12).map(|i| [i as f64 * 0.5, -(i as f64) * 0.25]).collect();
        write_bart(&base, &[4, 3, 1, 1], &data).unwrap();
        let (dims, got) = read_bart(&base).unwrap();
        assert_eq!(&dims[..4], &[4, 3, 1, 1]);
        assert_eq!(got.len(), 12);
        for (a, b) in got.iter().zip(&data) {
            assert!((a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
        }
        assert!(write_bart(&base, &[4, 4], &data).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
