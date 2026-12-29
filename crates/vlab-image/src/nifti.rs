//! Pure-Rust NIfTI-1 (`.nii`) 3D/4D volume reader and writer (zero external crates).
//!
//! Follows the NIfTI-1.1 specification (348-byte binary header + 4-byte extender, `vox_offset = 352`,
//! magic `"n+1\0"`). Supports little- and big-endian reading across `DT_UINT8`, `DT_INT16`,
//! `DT_INT32`, `DT_FLOAT32`, `DT_FLOAT64`, and `DT_UINT16`, applies `scl_slope`/`scl_inter`, and
//! preserves voxel spacing (`pixdim`) and the 4x4 `sform` affine matrix.

use std::fs;
use std::path::Path;
use vlab_primitives::error::{Error, Kind};

const HEADER_BYTES: usize = 348;
const DEFAULT_VOX_OFFSET: usize = 352;

/// NIfTI-1 datatype codes.
pub const DT_UINT8: i16 = 2;
pub const DT_INT16: i16 = 4;
pub const DT_INT32: i16 = 8;
pub const DT_FLOAT32: i16 = 16;
pub const DT_FLOAT64: i16 = 64;
pub const DT_UINT16: i16 = 512;

/// In-memory 3D/4D NIfTI-1 scalar volume (x-fastest Fortran/NIfTI voxel ordering, matching `vlab`).
#[derive(Clone, Debug)]
pub struct NiftiVolume {
    /// Volume dimensions `[nx, ny, nz, nt]` (`nt == 1` for 3D volumes).
    pub dims: [usize; 4],
    /// Voxel spacing `[dx, dy, dz]` in millimetres.
    pub voxel_mm: [f64; 3],
    /// Repetition time (4th pixdim) in seconds (0 when unused).
    pub tr_s: f64,
    /// 4x4 `sform` affine mapping `(i, j, k, 1)` voxel indices to mm coordinates.
    pub sform: [[f64; 4]; 4],
    /// Flattened voxel intensities (`nx * ny * nz * nt`, x-fastest).
    pub data: Vec<f64>,
    /// Optional 80-byte description stored in the header.
    pub descrip: String,
}

impl NiftiVolume {
    /// Construct a centered 3D NIfTI volume from `vlab` phantom dimensions and FOV (in metres).
    pub fn from_3d_fov_m(
        dims: [usize; 3],
        fov_m: [f64; 3],
        data: Vec<f64>,
        descrip: impl Into<String>,
    ) -> Result<Self, Error> {
        let count = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| Kind::Usage.error("NIfTI dimensions overflow"))?;
        if count == 0 || data.len() != count {
            return Err(Kind::Usage.error(format!(
                "NIfTI data length {} does not match dims {:?}",
                data.len(),
                dims
            )));
        }
        let mut voxel_mm = [1.0; 3];
        for a in 0..3 {
            if !fov_m[a].is_finite() || fov_m[a] <= 0.0 {
                return Err(Kind::Usage.error("NIfTI fov_m must be finite and positive"));
            }
            voxel_mm[a] = 1e3 * fov_m[a] / (dims[a] as f64);
        }
        let ox = -0.5 * (dims[0] as f64 - 1.0) * voxel_mm[0];
        let oy = -0.5 * (dims[1] as f64 - 1.0) * voxel_mm[1];
        let oz = -0.5 * (dims[2] as f64 - 1.0) * voxel_mm[2];
        let sform = [
            [voxel_mm[0], 0.0, 0.0, ox],
            [0.0, voxel_mm[1], 0.0, oy],
            [0.0, 0.0, voxel_mm[2], oz],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Ok(Self {
            dims: [dims[0], dims[1], dims[2], 1],
            voxel_mm,
            tr_s: 0.0,
            sform,
            data,
            descrip: descrip.into(),
        })
    }

    /// Encode this volume into a standard little-endian NIfTI-1 (`.nii`) byte buffer.
    /// `datatype` must be `DT_FLOAT32` (default clinical/NiBabel format) or `DT_FLOAT64`.
    pub fn to_bytes(&self, datatype: i16) -> Result<Vec<u8>, Error> {
        let count = self
            .dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Kind::Usage.error("NIfTI dimensions overflow"))?;
        if count == 0 || self.data.len() != count {
            return Err(Kind::Usage.error("NIfTI data length mismatch"));
        }
        let (bitpix, elem_bytes) = match datatype {
            DT_FLOAT32 => (32i16, 4usize),
            DT_FLOAT64 => (64i16, 8usize),
            _ => {
                return Err(
                    Kind::Usage.error("NIfTI writer supports DT_FLOAT32 (16) and DT_FLOAT64 (64)")
                );
            }
        };
        let mut out = vec![0u8; DEFAULT_VOX_OFFSET + count * elem_bytes];
        // sizeof_hdr = 348
        out[0..4].copy_from_slice(&(HEADER_BYTES as i32).to_le_bytes());
        // dim[0..8]
        let ndim: i16 = if self.dims[3] > 1 { 4 } else { 3 };
        let put_i16 = |buf: &mut [u8], off: usize, v: i16| {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };
        let put_f32 = |buf: &mut [u8], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        put_i16(&mut out, 40, ndim);
        for (i, &d) in self.dims.iter().enumerate() {
            let di = i16::try_from(d)
                .map_err(|_| Kind::Usage.error("NIfTI dimension exceeds i16::MAX (32767)"))?;
            put_i16(&mut out, 42 + 2 * i, di);
        }
        for i in 4..7 {
            put_i16(&mut out, 42 + 2 * i, 1);
        }
        // datatype & bitpix
        put_i16(&mut out, 70, datatype);
        put_i16(&mut out, 72, bitpix);
        // pixdim[0..8]
        put_f32(&mut out, 76, 1.0);
        put_f32(&mut out, 80, self.voxel_mm[0] as f32);
        put_f32(&mut out, 84, self.voxel_mm[1] as f32);
        put_f32(&mut out, 88, self.voxel_mm[2] as f32);
        put_f32(&mut out, 92, self.tr_s as f32);
        // vox_offset = 352.0
        put_f32(&mut out, 108, DEFAULT_VOX_OFFSET as f32);
        // scl_slope = 1.0, scl_inter = 0.0
        put_f32(&mut out, 112, 1.0);
        put_f32(&mut out, 116, 0.0);
        // xyzt_units: mm (2) | sec (8) = 10
        out[123] = 2 | 8;
        // descrip (80 bytes at offset 148)
        let db = self.descrip.as_bytes();
        let dlen = db.len().min(79);
        out[148..148 + dlen].copy_from_slice(&db[..dlen]);
        // qform_code = 0, sform_code = 1 (scanner anatomical)
        put_i16(&mut out, 252, 0);
        put_i16(&mut out, 254, 1);
        // srow_x, srow_y, srow_z at offsets 280, 296, 312
        for (r, row) in self.sform.iter().enumerate().take(3) {
            for (c, &val) in row.iter().enumerate() {
                put_f32(&mut out, 280 + 16 * r + 4 * c, val as f32);
            }
        }
        // magic = "n+1\0" at offset 344
        out[344..348].copy_from_slice(b"n+1\0");

        let body = &mut out[DEFAULT_VOX_OFFSET..];
        match datatype {
            DT_FLOAT32 => {
                for (i, &v) in self.data.iter().enumerate() {
                    body[4 * i..4 * i + 4].copy_from_slice(&(v as f32).to_le_bytes());
                }
            }
            DT_FLOAT64 => {
                for (i, &v) in self.data.iter().enumerate() {
                    body[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    }

    /// Write this volume to a `.nii` file on disk.
    pub fn write_file(&self, path: &Path, datatype: i16) -> Result<(), Error> {
        let bytes = self.to_bytes(datatype)?;
        fs::write(path, bytes)
            .map_err(|e| Kind::File.error(format!("failed to write {}: {e}", path.display())))
    }

    /// Parse a NIfTI-1 (`.nii`) byte buffer (little- or big-endian).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < HEADER_BYTES {
            return Err(Kind::File.error("NIfTI file shorter than 348-byte header"));
        }
        let le_hdr = i32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let be_hdr = i32::from_be_bytes(bytes[0..4].try_into().unwrap());
        let little = if le_hdr == HEADER_BYTES as i32 {
            true
        } else if be_hdr == HEADER_BYTES as i32 {
            false
        } else {
            return Err(Kind::File.error(format!(
                "invalid NIfTI-1 sizeof_hdr (le={le_hdr}, be={be_hdr}, expected 348)"
            )));
        };
        if &bytes[344..348] != b"n+1\0" {
            return Err(Kind::File.error("unsupported NIfTI magic (expected single-file `n+1`)"));
        }

        let get_i16 = |off: usize| -> i16 {
            let b: [u8; 2] = bytes[off..off + 2].try_into().unwrap();
            if little { i16::from_le_bytes(b) } else { i16::from_be_bytes(b) }
        };
        let get_u16 = |off: usize| -> u16 {
            let b: [u8; 2] = bytes[off..off + 2].try_into().unwrap();
            if little { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) }
        };
        let get_i32 = |off: usize| -> i32 {
            let b: [u8; 4] = bytes[off..off + 4].try_into().unwrap();
            if little { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) }
        };
        let get_f32 = |off: usize| -> f32 {
            let b: [u8; 4] = bytes[off..off + 4].try_into().unwrap();
            if little { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }
        };
        let get_f64 = |off: usize| -> f64 {
            let b: [u8; 8] = bytes[off..off + 8].try_into().unwrap();
            if little { f64::from_le_bytes(b) } else { f64::from_be_bytes(b) }
        };

        let ndim = get_i16(40);
        if !(1..=7).contains(&ndim) {
            return Err(Kind::File.error(format!("invalid NIfTI ndim={ndim}")));
        }
        let mut dims = [1usize; 4];
        for (i, slot) in dims.iter_mut().enumerate() {
            let raw = get_i16(42 + 2 * i);
            if i < ndim as usize {
                if raw <= 0 {
                    return Err(Kind::File.error(format!("invalid NIfTI dim[{i}]={raw}")));
                }
                *slot = raw as usize;
            }
        }
        let datatype = get_i16(70);
        let voxel_mm = [
            f64::from(get_f32(80)).abs().max(1e-6),
            f64::from(get_f32(84)).abs().max(1e-6),
            f64::from(get_f32(88)).abs().max(1e-6),
        ];
        let tr_s = f64::from(get_f32(92));
        let vox_offset_f = get_f32(108);
        let vox_offset = if vox_offset_f >= HEADER_BYTES as f32 {
            vox_offset_f as usize
        } else {
            DEFAULT_VOX_OFFSET
        };
        let mut slope = f64::from(get_f32(112));
        let mut inter = f64::from(get_f32(116));
        if !slope.is_finite() || slope == 0.0 {
            slope = 1.0;
            inter = 0.0;
        }
        if !inter.is_finite() {
            inter = 0.0;
        }
        let descrip_end = bytes[148..228].iter().position(|&b| b == 0).unwrap_or(80);
        let descrip = String::from_utf8_lossy(&bytes[148..148 + descrip_end]).into_owned();
        let sform_code = get_i16(254);
        let mut sform = [
            [voxel_mm[0], 0.0, 0.0, 0.0],
            [0.0, voxel_mm[1], 0.0, 0.0],
            [0.0, 0.0, voxel_mm[2], 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        if sform_code > 0 {
            for (r, row) in sform.iter_mut().take(3).enumerate() {
                for (c, cell) in row.iter_mut().enumerate() {
                    *cell = f64::from(get_f32(280 + 16 * r + 4 * c));
                }
            }
        }

        let count = dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Kind::File.error("NIfTI voxel count overflow"))?;
        let elem_bytes = match datatype {
            DT_UINT8 => 1,
            DT_INT16 | DT_UINT16 => 2,
            DT_INT32 | DT_FLOAT32 => 4,
            DT_FLOAT64 => 8,
            _ => return Err(Kind::File.error(format!("unsupported NIfTI datatype {datatype}"))),
        };
        let need = vox_offset
            .checked_add(
                count
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| Kind::File.error("NIfTI data byte length overflow"))?,
            )
            .ok_or_else(|| Kind::File.error("NIfTI offset overflow"))?;
        if bytes.len() < need {
            return Err(Kind::File
                .error(format!("NIfTI file truncated: need {need} bytes, got {}", bytes.len())));
        }

        let mut data = Vec::with_capacity(count);
        for i in 0..count {
            let off = vox_offset + i * elem_bytes;
            let raw = match datatype {
                DT_UINT8 => f64::from(bytes[off]),
                DT_INT16 => f64::from(get_i16(off)),
                DT_UINT16 => f64::from(get_u16(off)),
                DT_INT32 => f64::from(get_i32(off)),
                DT_FLOAT32 => f64::from(get_f32(off)),
                DT_FLOAT64 => get_f64(off),
                _ => unreachable!(),
            };
            data.push(raw * slope + inter);
        }
        Ok(Self { dims, voxel_mm, tr_s, sform, data, descrip })
    }

    /// Read a `.nii` file from disk.
    pub fn read_file(path: &Path) -> Result<Self, Error> {
        let bytes = fs::read(path)
            .map_err(|e| Kind::File.error(format!("failed to read {}: {e}", path.display())))?;
        Self::from_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nifti_f32_and_f64_roundtrip_and_rejects_truncated() {
        let dims = [4, 3, 2];
        let fov = [0.08, 0.06, 0.02];
        let vals: Vec<f64> = (0..24).map(|i| (i as f64) * 0.25 - 1.5).collect();
        let vol = NiftiVolume::from_3d_fov_m(dims, fov, vals.clone(), "vlab test").unwrap();

        for (dt, tol) in [(DT_FLOAT32, 1e-6), (DT_FLOAT64, 1e-15)] {
            let bytes = vol.to_bytes(dt).unwrap();
            let got = NiftiVolume::from_bytes(&bytes).unwrap();
            assert_eq!(got.dims, [4, 3, 2, 1]);
            assert_eq!(got.descrip, "vlab test");
            for a in 0..3 {
                assert!((got.voxel_mm[a] - vol.voxel_mm[a]).abs() < 1e-5);
            }
            for (&a, &b) in got.data.iter().zip(&vals) {
                assert!((a - b).abs() <= tol, "dt={dt}: {a} vs {b}");
            }
            // Truncated buffer must refuse cleanly without panic.
            assert!(NiftiVolume::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        }
        assert!(NiftiVolume::from_bytes(&[0u8; 100]).is_err());
    }
}
