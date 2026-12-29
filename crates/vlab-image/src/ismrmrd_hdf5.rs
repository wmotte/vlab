//! Pure-Rust HDF5 ISMRMRD (`.h5`) writer and reader — zero external C `libhdf5` dependency.
//!
//! Writes spec-compliant **HDF5 Superblock v2 + Object Header v2 (`OHDR`) + Global Heap (`GCOL`)**
//! files following the official ISMRMRD HDF5 schema:
//! - `/dataset/xml`: 1D variable-length UTF-8 string dataset (`shape = (1,)`) holding `<ismrmrdHeader>`
//! - `/dataset/data`: 1D compound dataset (`shape = (N,)`, 372 bytes/record):
//!   - `head` (340 bytes): official 23-field `ISMRMRD_AcquisitionHeader` compound (incl. `idx`)
//!   - `traj` (16 bytes): variable-length `<f4` array in `GCOL`
//!   - `data` (16 bytes): variable-length `<f4` interleaved complex array in `GCOL`
//!
//! Reads **both** HDF5 Superblock v0/v1 (symbol tables `TREE`/`SNOD`/`HEAP` + OHDR v1, the default
//! produced by `h5py` and `ismrmrd-python`, including both contiguous and uncompressed chunked
//! B-tree v1 datasets) and HDF5 Superblock v2/v3 (`OHDR` v2 + Link messages `0x0006`).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::ismrmrd::{ACQ_HEADER_BYTES, IsmrmrdAcquisition, IsmrmrdDataset};
use vlab_primitives::error::{Error, Kind};

const HDF5_SIG: [u8; 8] = [0x89, b'H', b'D', b'F', b'\r', b'\n', 0x1a, b'\n'];
const UNDEF_ADDR: u64 = u64::MAX;

// ---------------------------------------------------------------------------
// Jenkins lookup3 checksum (exact match to H5_checksum_lookup3 in libhdf5)
// ---------------------------------------------------------------------------

#[inline]
fn rot(x: u32, k: u32) -> u32 {
    x.rotate_left(k)
}

#[inline]
fn mix(a: &mut u32, b: &mut u32, c: &mut u32) {
    *a = a.wrapping_sub(*c);
    *a ^= rot(*c, 4);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= rot(*a, 6);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= rot(*b, 8);
    *b = b.wrapping_add(*a);
    *a = a.wrapping_sub(*c);
    *a ^= rot(*c, 16);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= rot(*a, 19);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= rot(*b, 4);
    *b = b.wrapping_add(*a);
}

#[inline]
fn final_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 14));
    *a ^= *c;
    *a = a.wrapping_sub(rot(*c, 11));
    *b ^= *a;
    *b = b.wrapping_sub(rot(*a, 25));
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 16));
    *a ^= *c;
    *a = a.wrapping_sub(rot(*c, 4));
    *b ^= *a;
    *b = b.wrapping_sub(rot(*a, 14));
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 24));
}

/// Official HDF5 `H5_checksum_lookup3` (Bob Jenkins `hashlittle`, initval = 0).
fn lookup3(data: &[u8]) -> u32 {
    let mut len = data.len();
    let mut a = 0xdead_beef_u32.wrapping_add(len as u32);
    let mut b = a;
    let mut c = a;
    let mut off = 0usize;
    while len > 12 {
        a = a.wrapping_add(u32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
        b = b.wrapping_add(u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()));
        c = c.wrapping_add(u32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap()));
        mix(&mut a, &mut b, &mut c);
        len -= 12;
        off += 12;
    }
    let rem = &data[off..];
    if !rem.is_empty() {
        let g = |i: usize| -> u32 { u32::from(rem[i]) };
        if len >= 12 {
            c = c.wrapping_add(g(11) << 24);
        }
        if len >= 11 {
            c = c.wrapping_add(g(10) << 16);
        }
        if len >= 10 {
            c = c.wrapping_add(g(9) << 8);
        }
        if len >= 9 {
            c = c.wrapping_add(g(8));
        }
        if len >= 8 {
            b = b.wrapping_add(g(7) << 24);
        }
        if len >= 7 {
            b = b.wrapping_add(g(6) << 16);
        }
        if len >= 6 {
            b = b.wrapping_add(g(5) << 8);
        }
        if len >= 5 {
            b = b.wrapping_add(g(4));
        }
        if len >= 4 {
            a = a.wrapping_add(g(3) << 24);
        }
        if len >= 3 {
            a = a.wrapping_add(g(2) << 16);
        }
        if len >= 2 {
            a = a.wrapping_add(g(1) << 8);
        }
        a = a.wrapping_add(g(0));
        final_mix(&mut a, &mut b, &mut c);
    }
    c
}

// ---------------------------------------------------------------------------
// HDF5 v2 Writer (Superblock v2 + OHDR v2 + GCOL Global Heap)
// ---------------------------------------------------------------------------

#[inline]
fn align8(n: usize) -> usize {
    (n + 7) & !7
}

/// Global Heap builder emitting one or more spec-compliant `GCOL` collections into a single flat
/// byte buffer (zero per-object `Vec<u8>` heap allocations).
struct GlobalHeapBuilder {
    buf: Vec<u8>,
    cur_col_start: usize,
    cur_objs: usize,
}

/// Limit per GCOL collection (~32 MiB or 32,000 objects, well within u16 index cap 65,535).
const MAX_GCOL_BYTES: usize = 32 * 1024 * 1024;
const MAX_GCOL_OBJS: usize = 32_000;
/// Maximum HDF5 continuation / B-tree recursion depth (prevents stack overflow on cyclic files).
const MAX_HDF5_DEPTH: usize = 32;
const MAX_HDF5_NAME: usize = 4096;
/// Hard safety cap on dataset byte allocation while reading untrusted HDF5 files.
const MAX_HDF5_ALLOC_BYTES: usize = 512 * 1024 * 1024;

impl GlobalHeapBuilder {
    fn with_capacity(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap), cur_col_start: 0, cur_objs: 0 }
    }

    fn start_collection(&mut self) {
        self.cur_col_start = self.buf.len();
        self.cur_objs = 0;
        self.buf.extend_from_slice(b"GCOL");
        self.buf.push(1); // version
        self.buf.extend_from_slice(&[0u8; 3]); // reserved
        self.buf.extend_from_slice(&0u64.to_le_bytes()); // total_size placeholder
    }

    fn flush_current(&mut self) {
        if self.cur_objs == 0 {
            return;
        }
        let cur_len = self.buf.len() - self.cur_col_start;
        let total_size = (cur_len + 16).max(4096);
        let rem = total_size - cur_len;
        // Object 0 = free space remaining in collection
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf.extend_from_slice(&0u32.to_le_bytes());
        self.buf.extend_from_slice(&(rem as u64).to_le_bytes());
        self.buf.resize(self.cur_col_start + total_size, 0);
        // Backpatch collection total_size at cur_col_start + 8..16
        self.buf[self.cur_col_start + 8..self.cur_col_start + 16]
            .copy_from_slice(&(total_size as u64).to_le_bytes());
        self.cur_objs = 0;
    }

    fn push_with<F: FnOnce(&mut Vec<u8>)>(
        &mut self,
        byte_len: usize,
        write_payload: F,
    ) -> (usize, u32) {
        let entry_sz = 16 + align8(byte_len);
        if self.cur_objs == 0 {
            self.start_collection();
        } else {
            let cur_body = (self.buf.len() - self.cur_col_start).saturating_sub(16);
            if cur_body + entry_sz > MAX_GCOL_BYTES || self.cur_objs >= MAX_GCOL_OBJS {
                self.flush_current();
                self.start_collection();
            }
        }
        self.cur_objs += 1;
        let idx = self.cur_objs as u16;
        self.buf.extend_from_slice(&idx.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // ref_count
        self.buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
        self.buf.extend_from_slice(&(byte_len as u64).to_le_bytes());
        let before = self.buf.len();
        write_payload(&mut self.buf);
        debug_assert_eq!(self.buf.len() - before, byte_len);
        let pad = align8(byte_len) - byte_len;
        self.buf.resize(self.buf.len() + pad, 0);
        (self.cur_col_start, u32::from(idx))
    }

    fn push_slice(&mut self, bytes: &[u8]) -> (usize, u32) {
        self.push_with(bytes.len(), |dst| dst.extend_from_slice(bytes))
    }

    fn finish(mut self) -> Vec<u8> {
        self.flush_current();
        self.buf
    }
}

/// Encode an HDF5 v2 Object Header (`OHDR`) from a list of `(msg_type, msg_flags, msg_payload)`.
fn encode_ohdr_v2(messages: &[(u8, u8, Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (mtype, mflags, payload) in messages {
        body.push(*mtype);
        body.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        body.push(*mflags);
        body.extend_from_slice(payload);
    }
    let chunk_size = body.len();
    let (size_field_bits, size_bytes): (u8, Vec<u8>) = if chunk_size <= u8::MAX as usize {
        (0, vec![chunk_size as u8])
    } else if chunk_size <= u16::MAX as usize {
        (1, (chunk_size as u16).to_le_bytes().to_vec())
    } else {
        (2, (chunk_size as u32).to_le_bytes().to_vec())
    };
    let mut out = Vec::with_capacity(6 + size_bytes.len() + chunk_size + 4);
    out.extend_from_slice(b"OHDR");
    out.push(2); // version
    out.push(size_field_bits); // flags (minimal v2 header, no timestamps/phase counts)
    out.extend_from_slice(&size_bytes);
    out.extend_from_slice(&body);
    let csum = lookup3(&out);
    out.extend_from_slice(&csum.to_le_bytes());
    out
}

/// Message 0x0006: Link message (hard link to object header at `target_addr`).
fn msg_link(name: &str, target_addr: u64) -> (u8, u8, Vec<u8>) {
    let nb = name.as_bytes();
    let mut p = Vec::with_capacity(4 + nb.len() + 8);
    p.push(1); // version 1
    // flags: bits 0-1 = 0 (1-byte name length), bit 4 = 1 (char set present, UTF-8)
    p.push(0x10);
    p.push(1); // character set = UTF-8
    p.push(nb.len() as u8);
    p.extend_from_slice(nb);
    p.extend_from_slice(&target_addr.to_le_bytes());
    (0x06, 0x00, p)
}

/// Message 0x0002: Link Info message (empty / compact links stored directly in OHDR).
fn msg_link_info() -> (u8, u8, Vec<u8>) {
    let mut p = Vec::with_capacity(18);
    p.push(0); // version 0
    p.push(0); // flags: no creation order tracking
    p.extend_from_slice(&UNDEF_ADDR.to_le_bytes()); // fractal heap address (none)
    p.extend_from_slice(&UNDEF_ADDR.to_le_bytes()); // name index v2 B-tree address (none)
    (0x02, 0x00, p)
}

/// Message 0x0001: Dataspace v2 (1D simple dataspace of length `len`).
fn msg_dataspace_1d(len: u64) -> (u8, u8, Vec<u8>) {
    let mut p = Vec::with_capacity(12);
    p.push(2); // version 2
    p.push(1); // dimensionality = 1
    p.push(0); // flags (no max dims)
    p.push(1); // type = 1 (simple)
    p.extend_from_slice(&len.to_le_bytes());
    (0x01, 0x00, p)
}

/// Message 0x0008: Contiguous Data Layout v3.
fn msg_layout_contiguous(addr: u64, size: u64) -> (u8, u8, Vec<u8>) {
    let mut p = Vec::with_capacity(18);
    p.push(3); // version 3
    p.push(1); // class 1 = contiguous
    p.extend_from_slice(&addr.to_le_bytes());
    p.extend_from_slice(&size.to_le_bytes());
    (0x08, 0x00, p)
}

/// Message 0x0005: Fill Value v3 (default fill value).
fn msg_fill_value() -> (u8, u8, Vec<u8>) {
    // version=3, flags: space alloc time=2 (late), fill write time=2 (if set), fill undefined=0
    (0x05, 0x00, vec![3, 0x0a])
}

// --- Datatype encoders (HDF5 Datatype Message 0x0003) ---

/// Unsigned/signed little-endian integer datatype (version 1, class 0).
fn dt_int(bytes: u32, signed: bool) -> Vec<u8> {
    let mut p = Vec::with_capacity(12);
    p.push(0x10); // version 1 (high nibble) | class 0 Fixed-Point (low nibble)
    p.push(if signed { 0x08 } else { 0x00 }); // bit 0=0 (LE), bit 3 = signed
    p.push(0x00);
    p.push(0x00);
    p.extend_from_slice(&bytes.to_le_bytes());
    p.extend_from_slice(&0u16.to_le_bytes()); // bit offset = 0
    p.extend_from_slice(&((bytes * 8) as u16).to_le_bytes()); // bit precision
    p
}

/// IEEE 754 little-endian 32-bit float datatype (version 1, class 1).
fn dt_f32() -> Vec<u8> {
    let mut p = Vec::with_capacity(20);
    p.push(0x11); // version 1 | class 1 Floating-Point
    p.push(0x20); // LE, low/high pad 0, mantissa norm = 2 (implied MSB)
    p.push(31); // sign bit location = 31
    p.push(0x00);
    p.extend_from_slice(&4u32.to_le_bytes()); // 4 bytes
    p.extend_from_slice(&0u16.to_le_bytes()); // bit offset
    p.extend_from_slice(&32u16.to_le_bytes()); // bit precision
    p.push(23); // exponent location
    p.push(8); // exponent size
    p.push(0); // mantissa location
    p.push(23); // mantissa size
    p.extend_from_slice(&127u32.to_le_bytes()); // exponent bias
    p
}

/// 1D fixed-length Array datatype (version 3, class 10) wrapping `base_dt`.
fn dt_array_1d(len: u32, base_dt: &[u8]) -> Vec<u8> {
    let elem_size = u32::from_le_bytes(base_dt[4..8].try_into().unwrap());
    let total_size = elem_size * len;
    let mut p = Vec::with_capacity(8 + 1 + 4 + base_dt.len());
    p.push(0x3a); // version 3 | class 10 Array
    p.extend_from_slice(&[0u8; 3]);
    p.extend_from_slice(&total_size.to_le_bytes());
    p.push(1); // dimensionality = 1
    p.extend_from_slice(&len.to_le_bytes());
    p.extend_from_slice(base_dt);
    p
}

/// Variable-Length Sequence datatype (version 1, class 9, type=0 sequence) wrapping `base_dt`.
fn dt_vlen_seq(base_dt: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(8 + base_dt.len());
    p.push(0x19); // version 1 | class 9 Variable-Length
    p.push(0x00); // type=0 (sequence)
    p.push(0x00);
    p.push(0x00);
    p.extend_from_slice(&16u32.to_le_bytes()); // on-disk vlen ref size (4 + 8 + 4)
    p.extend_from_slice(base_dt);
    p
}

/// Variable-Length UTF-8 String datatype (version 1, class 9, type=1 string).
fn dt_vlen_utf8_string() -> Vec<u8> {
    // Base type: 1-byte fixed-length ASCII/UTF-8 character string (class 3, v1)
    let mut base = Vec::with_capacity(8);
    base.push(0x13); // version 1 | class 3 String
    base.push(0x00); // null-terminated padding
    base.push(0x00);
    base.push(0x00);
    base.extend_from_slice(&1u32.to_le_bytes());

    let mut p = Vec::with_capacity(8 + base.len());
    p.push(0x19); // version 1 | class 9 Variable-Length
    // bits 0-3: type = 1 (string); bits 4-7: padding = 0 (null-terminated); bits 8-11: charset = 1 (UTF-8)
    p.push(0x01);
    p.push(0x01);
    p.push(0x00);
    p.extend_from_slice(&16u32.to_le_bytes());
    p.extend_from_slice(&base);
    p
}

/// Compound datatype (version 3, class 6 — compact, no 8-byte name padding).
fn dt_compound(total_bytes: u32, members: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
    let n = members.len() as u32;
    // In Compound v3, byte offset width is the minimum number of bytes to represent `total_bytes`.
    let off_width: usize = if total_bytes <= u8::MAX as u32 {
        1
    } else if total_bytes <= u16::MAX as u32 {
        2
    } else {
        4
    };
    let mut p = vec![
        0x36, // version 3 | class 6 Compound
        (n & 0xff) as u8,
        ((n >> 8) & 0xff) as u8,
        ((n >> 16) & 0xff) as u8,
    ];
    p.extend_from_slice(&total_bytes.to_le_bytes());
    for (name, offset, mdt) in members {
        p.extend_from_slice(name.as_bytes());
        p.push(0); // NUL terminator
        match off_width {
            1 => p.push(*offset as u8),
            2 => p.extend_from_slice(&(*offset as u16).to_le_bytes()),
            _ => p.extend_from_slice(&offset.to_le_bytes()),
        }
        p.extend_from_slice(mdt);
    }
    p
}

/// Build the official 340-byte ISMRMRD `ISMRMRD_AcquisitionHeader` HDF5 compound datatype.
fn dt_ismrmrd_head() -> Vec<u8> {
    let u16_t = dt_int(2, false);
    let u32_t = dt_int(4, false);
    let u64_t = dt_int(8, false);
    let i32_t = dt_int(4, true);
    let f32_t = dt_f32();

    let idx_dt = dt_compound(
        34,
        &[
            ("kspace_encode_step_1", 0, u16_t.clone()),
            ("kspace_encode_step_2", 2, u16_t.clone()),
            ("average", 4, u16_t.clone()),
            ("slice", 6, u16_t.clone()),
            ("contrast", 8, u16_t.clone()),
            ("phase", 10, u16_t.clone()),
            ("repetition", 12, u16_t.clone()),
            ("set", 14, u16_t.clone()),
            ("segment", 16, u16_t.clone()),
            ("user", 18, dt_array_1d(8, &u16_t)),
        ],
    );

    dt_compound(
        ACQ_HEADER_BYTES as u32,
        &[
            ("version", 0, u16_t.clone()),
            ("flags", 2, u64_t.clone()),
            ("measurement_uid", 10, u32_t.clone()),
            ("scan_counter", 14, u32_t.clone()),
            ("acquisition_time_stamp", 18, u32_t.clone()),
            ("physiology_time_stamp", 22, dt_array_1d(3, &u32_t)),
            ("number_of_samples", 34, u16_t.clone()),
            ("available_channels", 36, u16_t.clone()),
            ("active_channels", 38, u16_t.clone()),
            ("channel_mask", 40, dt_array_1d(16, &u64_t)),
            ("discard_pre", 168, u16_t.clone()),
            ("discard_post", 170, u16_t.clone()),
            ("center_sample", 172, u16_t.clone()),
            ("encoding_space_ref", 174, u16_t.clone()),
            ("trajectory_dimensions", 176, u16_t.clone()),
            ("sample_time_us", 178, f32_t.clone()),
            ("position", 182, dt_array_1d(3, &f32_t)),
            ("read_dir", 194, dt_array_1d(3, &f32_t)),
            ("phase_dir", 206, dt_array_1d(3, &f32_t)),
            ("slice_dir", 218, dt_array_1d(3, &f32_t)),
            ("patient_table_position", 230, dt_array_1d(3, &f32_t)),
            ("idx", 242, idx_dt),
            ("user_int", 276, dt_array_1d(8, &i32_t)),
            ("user_float", 308, dt_array_1d(8, &f32_t)),
        ],
    )
}

/// Build the official 372-byte ISMRMRD `/dataset/data` compound datatype `(head, traj, data)`.
fn dt_ismrmrd_acquisition() -> Vec<u8> {
    let f32_t = dt_f32();
    let vlen_f32 = dt_vlen_seq(&f32_t);
    dt_compound(
        372,
        &[("head", 0, dt_ismrmrd_head()), ("traj", 340, vlen_f32.clone()), ("data", 356, vlen_f32)],
    )
}

/// Serialize an [`IsmrmrdDataset`] directly into a standard HDF5 `.h5` file readable by
/// Python `h5py`, `ismrmrd`, `Gadgetron`, `MRIReco.jl`, and `KomaMRI.jl`.
pub fn to_hdf5_bytes(ds: &IsmrmrdDataset) -> Result<Vec<u8>, Error> {
    let est_payload: usize = ds.xml_header.len()
        + ds.acquisitions.iter().map(|a| a.traj.len() * 4 + a.data.len() * 8 + 48).sum::<usize>()
        + 4096;
    let mut gheap = GlobalHeapBuilder::with_capacity(est_payload);
    let xml_bytes = ds.xml_header.as_bytes();
    let xml_len = xml_bytes.len() as u32;
    let xml_ref = if xml_bytes.is_empty() { (0usize, 0u32) } else { gheap.push_slice(xml_bytes) };

    let mut acq_refs = Vec::with_capacity(ds.acquisitions.len());
    for acq in &ds.acquisitions {
        let traj_len = acq.traj.len() as u32;
        let traj_ref = if acq.traj.is_empty() {
            (0usize, 0u32)
        } else {
            gheap.push_with(acq.traj.len() * 4, |dst| {
                for &v in &acq.traj {
                    dst.extend_from_slice(&v.to_le_bytes());
                }
            })
        };
        let data_len = (acq.data.len() * 2) as u32;
        let data_ref = if acq.data.is_empty() {
            (0usize, 0u32)
        } else {
            gheap.push_with(acq.data.len() * 8, |dst| {
                for &[re, im] in &acq.data {
                    dst.extend_from_slice(&re.to_le_bytes());
                    dst.extend_from_slice(&im.to_le_bytes());
                }
            })
        };
        acq_refs.push((traj_len, traj_ref, data_len, data_ref));
    }
    let gheap_bytes = gheap.finish();

    // Two-pass layout calculation so all file offsets are exact to the byte:
    //   [Superblock v2 (48B)]
    //   [Root OHDR]
    //   [/dataset OHDR]
    //   [/dataset/xml OHDR]
    //   [/dataset/data OHDR]
    //   [xml raw data (16B)]
    //   [data raw records (N * 372B)]
    //   [GCOL global heap collections]
    let xml_dt = dt_vlen_utf8_string();
    let acq_dt = dt_ismrmrd_acquisition();
    let n_acq = ds.acquisitions.len() as u64;

    // Dummy addresses for exact OHDR sizes (all addresses are fixed 8-byte u64!).
    let root_ohdr_sz = encode_ohdr_v2(&[msg_link_info(), msg_link("dataset", 0)]).len();
    let group_ohdr_sz =
        encode_ohdr_v2(&[msg_link_info(), msg_link("xml", 0), msg_link("data", 0)]).len();
    let xml_ohdr_sz = encode_ohdr_v2(&[
        msg_dataspace_1d(1),
        (0x03, 0x00, xml_dt.clone()),
        msg_fill_value(),
        msg_layout_contiguous(0, 16),
    ])
    .len();
    let data_ohdr_sz = encode_ohdr_v2(&[
        msg_dataspace_1d(n_acq),
        (0x03, 0x00, acq_dt.clone()),
        msg_fill_value(),
        msg_layout_contiguous(0, n_acq * 372),
    ])
    .len();

    let root_addr: u64 = 48;
    let group_addr = align8(root_addr as usize + root_ohdr_sz) as u64;
    let xml_ohdr_addr = align8(group_addr as usize + group_ohdr_sz) as u64;
    let data_ohdr_addr = align8(xml_ohdr_addr as usize + xml_ohdr_sz) as u64;
    let xml_data_addr = align8(data_ohdr_addr as usize + data_ohdr_sz) as u64;
    let acq_data_addr = align8(xml_data_addr as usize + 16) as u64;
    let gheap_base_addr = align8(acq_data_addr as usize + (n_acq as usize) * 372) as u64;
    let eof_addr = gheap_base_addr + gheap_bytes.len() as u64;

    let mut out = Vec::with_capacity(eof_addr as usize);

    // 1. Superblock v2 (48 bytes)
    out.extend_from_slice(&HDF5_SIG);
    out.push(2); // superblock version 2
    out.push(8); // offset size
    out.push(8); // length size
    out.push(0); // consistency flags
    out.extend_from_slice(&0u64.to_le_bytes()); // base addr
    out.extend_from_slice(&UNDEF_ADDR.to_le_bytes()); // superblock ext addr
    out.extend_from_slice(&eof_addr.to_le_bytes()); // EOF
    out.extend_from_slice(&root_addr.to_le_bytes()); // root OHDR addr
    let sb_csum = lookup3(&out);
    out.extend_from_slice(&sb_csum.to_le_bytes());
    debug_assert_eq!(out.len(), 48);

    // 2. Root OHDR
    out.extend_from_slice(&encode_ohdr_v2(&[msg_link_info(), msg_link("dataset", group_addr)]));
    out.resize(group_addr as usize, 0);

    // 3. /dataset OHDR
    out.extend_from_slice(&encode_ohdr_v2(&[
        msg_link_info(),
        msg_link("xml", xml_ohdr_addr),
        msg_link("data", data_ohdr_addr),
    ]));
    out.resize(xml_ohdr_addr as usize, 0);

    // 4. /dataset/xml OHDR
    out.extend_from_slice(&encode_ohdr_v2(&[
        msg_dataspace_1d(1),
        (0x03, 0x00, xml_dt),
        msg_fill_value(),
        msg_layout_contiguous(xml_data_addr, 16),
    ]));
    out.resize(data_ohdr_addr as usize, 0);

    // 5. /dataset/data OHDR
    out.extend_from_slice(&encode_ohdr_v2(&[
        msg_dataspace_1d(n_acq),
        (0x03, 0x00, acq_dt),
        msg_fill_value(),
        msg_layout_contiguous(acq_data_addr, n_acq * 372),
    ]));
    out.resize(xml_data_addr as usize, 0);

    // 6. /dataset/xml 16-byte vlen reference
    out.extend_from_slice(&xml_len.to_le_bytes());
    out.extend_from_slice(&(gheap_base_addr + xml_ref.0 as u64).to_le_bytes());
    out.extend_from_slice(&xml_ref.1.to_le_bytes());
    out.resize(acq_data_addr as usize, 0);

    // 7. /dataset/data records (N * 372 bytes)
    for (acq, &(tlen, tref, dlen, dref)) in ds.acquisitions.iter().zip(&acq_refs) {
        out.extend_from_slice(&acq.encode_header());
        // traj vlen
        out.extend_from_slice(&tlen.to_le_bytes());
        let t_addr = if tlen == 0 { 0u64 } else { gheap_base_addr + tref.0 as u64 };
        out.extend_from_slice(&t_addr.to_le_bytes());
        out.extend_from_slice(&tref.1.to_le_bytes());
        // data vlen
        out.extend_from_slice(&dlen.to_le_bytes());
        let d_addr = if dlen == 0 { 0u64 } else { gheap_base_addr + dref.0 as u64 };
        out.extend_from_slice(&d_addr.to_le_bytes());
        out.extend_from_slice(&dref.1.to_le_bytes());
    }
    out.resize(gheap_base_addr as usize, 0);

    // 8. Global Heap collections
    out.extend_from_slice(&gheap_bytes);
    debug_assert_eq!(out.len() as u64, eof_addr);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Pure-Rust HDF5 Reader (supports BOTH Superblock v0/v1 AND v2/v3,
// contiguous AND uncompressed B-tree v1 chunked ISMRMRD datasets!)
// ---------------------------------------------------------------------------

struct H5Reader<'a> {
    bytes: &'a [u8],
    off_sz: usize,
    len_sz: usize,
    /// Place and size of the objects in every global heap that was opened.
    heaps: RefCell<HashMap<u64, HeapIndex>>,
    /// Tree nodes and header continuations read so far. A file that comes back to one is a loop.
    visited: RefCell<HashSet<u64>>,
}

type HeapIndex = HashMap<u32, (usize, usize)>;

#[derive(Clone, Debug)]
enum DataLayout {
    Compact(Vec<u8>),
    Contiguous { addr: u64, size: u64 },
    ChunkedV1 { btree_addr: u64, chunk_elems: u64, elem_size: u64 },
    ChunkedV4 { idx_type: u8, addr: u64, chunk_elems: u64 },
}

#[derive(Default)]
struct ParsedOhdr {
    links: Vec<(String, u64)>,
    symtab: Option<(u64, u64)>, // (btree_addr, local_heap_addr)
    dataspace_len: Option<u64>,
    datatype: Option<Vec<u8>>,
    layout: Option<DataLayout>,
    /// Messages of this header (version 2) carry their order of creation.
    has_order: bool,
}

impl<'a> H5Reader<'a> {
    /// `off_sz` and `len_sz` are the widths of an address and of a length in this file.
    fn new(bytes: &'a [u8], off_sz: usize, len_sz: usize) -> Result<Self, Error> {
        if ![off_sz, len_sz].iter().all(|w| matches!(w, 4 | 8)) {
            return Err(Kind::File.error("HDF5 addresses and lengths must take 4 or 8 bytes"));
        }
        Ok(Self { bytes, off_sz, len_sz, heaps: RefCell::default(), visited: RefCell::default() })
    }

    fn visit_once(&self, addr: u64) -> Result<(), Error> {
        if self.visited.borrow_mut().insert(addr) {
            Ok(())
        } else {
            Err(Kind::File.error(format!("HDF5 structure at 0x{addr:x} is linked twice")))
        }
    }

    fn byte(&self, off: usize) -> Result<u8, Error> {
        Ok(self.slice(off, 1)?[0])
    }

    fn slice(&self, off: usize, len: usize) -> Result<&'a [u8], Error> {
        let end = off.checked_add(len).ok_or_else(|| Kind::File.error("HDF5 offset overflow"))?;
        if end > self.bytes.len() {
            return Err(Kind::File.error("truncated HDF5 file"));
        }
        Ok(&self.bytes[off..end])
    }

    fn u16_at(&self, off: usize) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.slice(off, 2)?.try_into().unwrap()))
    }

    fn u32_at(&self, off: usize) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.slice(off, 4)?.try_into().unwrap()))
    }

    fn u64_at(&self, off: usize) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.slice(off, 8)?.try_into().unwrap()))
    }

    fn read_var_uint(&self, off: usize, width: usize) -> Result<u64, Error> {
        match width {
            1 => Ok(u64::from(self.slice(off, 1)?[0])),
            2 => Ok(u64::from(self.u16_at(off)?)),
            4 => Ok(u64::from(self.u32_at(off)?)),
            8 => self.u64_at(off),
            _ => Err(Kind::File.error(format!("unsupported HDF5 integer width {width}"))),
        }
    }

    fn read_addr(&self, off: usize) -> Result<u64, Error> {
        self.read_var_uint(off, self.off_sz)
    }

    fn read_len(&self, off: usize) -> Result<u64, Error> {
        self.read_var_uint(off, self.len_sz)
    }

    fn is_undef(&self, addr: u64) -> bool {
        match self.off_sz {
            4 => addr == u32::MAX as u64,
            _ => addr == u64::MAX,
        }
    }

    fn read_cstr(&self, off: usize) -> Result<String, Error> {
        if off >= self.bytes.len() {
            return Err(Kind::File.error("HDF5 string offset out of bounds"));
        }
        let nul = self.bytes[off..]
            .iter()
            .take(MAX_HDF5_NAME)
            .position(|&b| b == 0)
            .ok_or_else(|| Kind::File.error("unterminated HDF5 string"))?;
        String::from_utf8(self.bytes[off..off + nul].to_vec())
            .map_err(|_| Kind::File.error("invalid UTF-8 in HDF5 string"))
    }

    /// Read a Global Heap (`GCOL`) object at `(heap_addr, obj_idx)`. A heap is walked once.
    fn read_gcol_object(&self, heap_addr: u64, obj_idx: u32) -> Result<&'a [u8], Error> {
        let mut heaps = self.heaps.borrow_mut();
        let index = match heaps.entry(heap_addr) {
            std::collections::hash_map::Entry::Occupied(known) => known.into_mut(),
            std::collections::hash_map::Entry::Vacant(new) => {
                new.insert(self.index_gcol(heap_addr)?)
            }
        };
        let &(off, len) = index.get(&obj_idx).ok_or_else(|| {
            Kind::File.error(format!("HDF5 GCOL object {obj_idx} not found at 0x{heap_addr:x}"))
        })?;
        self.slice(off, len)
    }

    fn index_gcol(&self, heap_addr: u64) -> Result<HeapIndex, Error> {
        let base = heap_addr as usize;
        if self.slice(base, 4)? != b"GCOL" {
            return Err(Kind::File.error("invalid HDF5 GCOL signature"));
        }
        let ver = self.byte(base + 4)?;
        if ver != 1 {
            return Err(Kind::File.error(format!("unsupported HDF5 GCOL version {ver}")));
        }
        let hdr_sz = 8 + self.len_sz;
        let col_sz = self.read_len(base + 8)? as usize;
        let col_end = base.saturating_add(col_sz).min(self.bytes.len());
        let mut cur = base + hdr_sz;
        let mut index = HeapIndex::new();
        while cur + 8 + self.len_sz <= col_end {
            let idx = self.u16_at(cur)?;
            if idx == 0 {
                break;
            }
            let sz = self.read_len(cur + 8)? as usize;
            let data_off = cur + 8 + self.len_sz;
            // A size beyond the heap would send the walk back or around.
            if sz > col_end - data_off {
                return Err(Kind::File.error(format!(
                    "HDF5 GCOL object {idx} at 0x{heap_addr:x} runs past the end of its heap"
                )));
            }
            index.entry(u32::from(idx)).or_insert((data_off, sz));
            cur = data_off + align8(sz);
        }
        Ok(index)
    }

    fn parse_message(
        &self,
        mtype: u8,
        payload: &[u8],
        out: &mut ParsedOhdr,
        depth: usize,
    ) -> Result<(), Error> {
        if depth > MAX_HDF5_DEPTH {
            return Err(Kind::File.error("HDF5 object header nesting exceeds limit"));
        }
        match mtype {
            0x01 => {
                // Dataspace
                if payload.len() < 4 {
                    return Ok(());
                }
                let ver = payload[0];
                let rank = payload[1] as usize;
                let dim_off = if ver == 1 { 8 } else { 4 };
                if rank == 0 {
                    out.dataspace_len = Some(1);
                } else if dim_off + self.len_sz <= payload.len() {
                    let dim0 = self.read_len_slice(payload, dim_off)?;
                    out.dataspace_len = Some(dim0);
                }
            }
            0x03 => {
                // Datatype
                out.datatype = Some(payload.to_vec());
            }
            0x06 => {
                // Link message (OHDR v2)
                if payload.len() < 3 {
                    return Ok(());
                }
                let flags = payload[1];
                let mut pos = 2usize;
                let link_type = if flags & 0x08 != 0 {
                    pos += 1;
                    payload[2]
                } else {
                    0 // hard link
                };
                if flags & 0x04 != 0 {
                    pos += 8; // creation order
                }
                if flags & 0x10 != 0 {
                    pos += 1; // character set
                }
                let name_len_width = 1usize << (flags & 0x03);
                let name_len = self.read_var_slice(payload, pos, name_len_width)? as usize;
                pos += name_len_width;
                if name_len > payload.len() - pos {
                    return Err(Kind::File.error("truncated HDF5 link name"));
                }
                let name = String::from_utf8_lossy(&payload[pos..pos + name_len]).into_owned();
                pos += name_len;
                if link_type == 0 && pos + self.off_sz <= payload.len() {
                    let addr = self.read_var_slice(payload, pos, self.off_sz)?;
                    out.links.push((name, addr));
                }
            }
            0x08 => {
                // Data layout
                if payload.len() < 2 {
                    return Ok(());
                }
                let ver = payload[0];
                if ver == 3 || ver == 4 {
                    let class = payload[1];
                    match class {
                        0 => {
                            // Compact
                            if payload.len() >= 4 {
                                let sz = u16::from_le_bytes([payload[2], payload[3]]) as usize;
                                if 4 + sz <= payload.len() {
                                    out.layout =
                                        Some(DataLayout::Compact(payload[4..4 + sz].to_vec()));
                                }
                            }
                        }
                        1 => {
                            // Contiguous
                            let addr = self.read_var_slice(payload, 2, self.off_sz)?;
                            let size =
                                self.read_var_slice(payload, 2 + self.off_sz, self.len_sz)?;
                            out.layout = Some(DataLayout::Contiguous { addr, size });
                        }
                        2 if ver == 3 => {
                            // Chunked v3 (B-tree v1)
                            if payload.len() >= 3 {
                                let ndim = payload[2] as usize;
                                let btree_addr = self.read_var_slice(payload, 3, self.off_sz)?;
                                let dim_off = 3 + self.off_sz;
                                if let Some(dims_bytes) = ndim.checked_mul(4)
                                    && let Some(end_off) = dim_off.checked_add(dims_bytes)
                                    && ndim >= 2
                                    && end_off <= payload.len()
                                {
                                    let chunk_elems = u32::from_le_bytes(
                                        payload[dim_off..dim_off + 4].try_into().unwrap(),
                                    ) as u64;
                                    let elem_size = u32::from_le_bytes(
                                        payload[dim_off + (ndim - 1) * 4..end_off]
                                            .try_into()
                                            .unwrap(),
                                    ) as u64;
                                    out.layout = Some(DataLayout::ChunkedV1 {
                                        btree_addr,
                                        chunk_elems,
                                        elem_size,
                                    });
                                }
                            }
                        }
                        2 if ver == 4 => {
                            // Chunked v4 (Single Chunk, Implicit, Fixed Array, Extensible Array)
                            if payload.len() >= 6 {
                                let flags = payload[2];
                                let ndim = payload[3] as usize;
                                let dim_enc_sz = payload[4] as usize;
                                let mut p = 5usize;
                                if ndim >= 1
                                    && matches!(dim_enc_sz, 1 | 2 | 4 | 8)
                                    && p + ndim * dim_enc_sz < payload.len()
                                {
                                    let chunk_elems =
                                        self.read_var_slice(payload, p, dim_enc_sz)?;
                                    p += ndim * dim_enc_sz;
                                    let idx_type = payload[p];
                                    p += 1;
                                    match idx_type {
                                        1 => {
                                            // Single chunk
                                            if flags & 0x02 != 0 {
                                                // filtered single chunk: skip filtered_size + filter_mask
                                                p += self.len_sz + 4;
                                            }
                                            if p + self.off_sz <= payload.len() {
                                                let addr =
                                                    self.read_var_slice(payload, p, self.off_sz)?;
                                                out.layout = Some(DataLayout::ChunkedV4 {
                                                    idx_type,
                                                    addr,
                                                    chunk_elems,
                                                });
                                            }
                                        }
                                        2 => {
                                            // Implicit (contiguous chunks, no index)
                                            if p + self.off_sz <= payload.len() {
                                                let addr =
                                                    self.read_var_slice(payload, p, self.off_sz)?;
                                                out.layout = Some(DataLayout::ChunkedV4 {
                                                    idx_type,
                                                    addr,
                                                    chunk_elems,
                                                });
                                            }
                                        }
                                        3 => {
                                            // Fixed array: page_bits(1) + addr(off_sz)
                                            p += 1;
                                            if p + self.off_sz <= payload.len() {
                                                let addr =
                                                    self.read_var_slice(payload, p, self.off_sz)?;
                                                out.layout = Some(DataLayout::ChunkedV4 {
                                                    idx_type,
                                                    addr,
                                                    chunk_elems,
                                                });
                                            }
                                        }
                                        4 => {
                                            // Extensible array: 5 config bytes + addr(off_sz)
                                            p += 5;
                                            if p + self.off_sz <= payload.len() {
                                                let addr =
                                                    self.read_var_slice(payload, p, self.off_sz)?;
                                                out.layout = Some(DataLayout::ChunkedV4 {
                                                    idx_type,
                                                    addr,
                                                    chunk_elems,
                                                });
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                } else if (ver == 1 || ver == 2) && payload.len() >= 3 {
                    let ndim = payload[1] as usize;
                    let class = payload[2];
                    if class == 1 && payload.len() >= 8 + self.off_sz {
                        let addr = self.read_var_slice(payload, 8, self.off_sz)?;
                        let mut sz = 1u64;
                        let mut p = 8 + self.off_sz;
                        for _ in 0..ndim {
                            if p + 4 <= payload.len() {
                                let dim = u32::from_le_bytes(payload[p..p + 4].try_into().unwrap())
                                    as u64;
                                sz = sz.checked_mul(dim).ok_or_else(|| {
                                    Kind::File.error("HDF5 dataset layout size overflow")
                                })?;
                                p += 4;
                            }
                        }
                        out.layout = Some(DataLayout::Contiguous { addr, size: sz });
                    }
                }
            }
            0x0b => {
                // Filter pipeline: refuse compressed datasets cleanly rather than misreading
                if payload.len() >= 2 && payload[1] > 0 {
                    return Err(Kind::Refused.error(
                        "compressed HDF5 ISMRMRD datasets are not supported; save uncompressed",
                    ));
                }
            }
            0x10 => {
                // Object Header Continuation
                if payload.len() >= self.off_sz + self.len_sz {
                    let cont_addr = self.read_var_slice(payload, 0, self.off_sz)?;
                    let cont_len = self.read_var_slice(payload, self.off_sz, self.len_sz)?;
                    self.parse_continuation(cont_addr, cont_len as usize, out, depth + 1)?;
                }
            }
            0x11 => {
                // Symbol Table message (OHDR v1 group)
                if payload.len() >= 2 * self.off_sz {
                    let btree = self.read_var_slice(payload, 0, self.off_sz)?;
                    let heap = self.read_var_slice(payload, self.off_sz, self.off_sz)?;
                    out.symtab = Some((btree, heap));
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn read_var_slice(&self, s: &[u8], off: usize, width: usize) -> Result<u64, Error> {
        if off.checked_add(width).is_none_or(|end| end > s.len()) {
            return Err(Kind::File.error("truncated HDF5 message field"));
        }
        match width {
            1 => Ok(u64::from(s[off])),
            2 => Ok(u64::from(u16::from_le_bytes([s[off], s[off + 1]]))),
            4 => Ok(u64::from(u32::from_le_bytes(s[off..off + 4].try_into().unwrap()))),
            8 => Ok(u64::from_le_bytes(s[off..off + 8].try_into().unwrap())),
            _ => Err(Kind::File.error("invalid HDF5 field width")),
        }
    }

    fn read_len_slice(&self, s: &[u8], off: usize) -> Result<u64, Error> {
        self.read_var_slice(s, off, self.len_sz)
    }

    fn parse_continuation(
        &self,
        addr: u64,
        len: usize,
        out: &mut ParsedOhdr,
        depth: usize,
    ) -> Result<(), Error> {
        if depth > MAX_HDF5_DEPTH {
            return Err(Kind::File.error("HDF5 continuation nesting exceeds limit"));
        }
        self.visit_once(addr)?;
        let base = addr as usize;
        self.slice(base, len)?;
        if len >= 8 && self.slice(base, 4)? == b"OCHK" {
            // OHDR v2 continuation chunk (ends with 4-byte checksum)
            self.parse_v2_messages(base + 4, base + len - 4, out, depth)
        } else {
            // OHDR v1 continuation block
            self.parse_v1_messages(base, base + len, out, depth)
        }
    }

    fn parse_v2_messages(
        &self,
        mut pos: usize,
        end: usize,
        out: &mut ParsedOhdr,
        depth: usize,
    ) -> Result<(), Error> {
        let extra = if out.has_order { 2 } else { 0 };
        while pos + 4 + extra <= end {
            let mtype = self.bytes[pos];
            let msize = self.u16_at(pos + 1)? as usize;
            let payload_off = pos + 4 + extra;
            if payload_off + msize > end {
                break;
            }
            if mtype != 0 {
                let payload = self.slice(payload_off, msize)?;
                self.parse_message(mtype, payload, out, depth)?;
            }
            pos = payload_off + msize;
        }
        Ok(())
    }

    fn parse_v1_messages(
        &self,
        mut pos: usize,
        end: usize,
        out: &mut ParsedOhdr,
        depth: usize,
    ) -> Result<(), Error> {
        while pos + 8 <= end {
            let mtype = self.u16_at(pos)? as u8;
            let msize = self.u16_at(pos + 2)? as usize;
            let payload_off = pos + 8;
            if payload_off + msize > end {
                break;
            }
            if mtype != 0 {
                let payload = self.slice(payload_off, msize)?;
                self.parse_message(mtype, payload, out, depth)?;
            }
            pos = payload_off + align8(msize);
        }
        Ok(())
    }

    fn parse_ohdr(&self, addr: u64) -> Result<ParsedOhdr, Error> {
        let base = addr as usize;
        let mut out = ParsedOhdr::default();
        if self.slice(base, 4)? == b"OHDR" {
            // Version 2 Object Header
            let flags = self.byte(base + 5)?;
            let mut pos = base + 6;
            if flags & 0x20 != 0 {
                pos += 16; // access/mod/change/birth timestamps
            }
            if flags & 0x10 != 0 {
                pos += 4; // attribute phase change values
            }
            let sz_width = 1usize << (flags & 0x03);
            let chunk0_sz = self.read_var_uint(pos, sz_width)? as usize;
            pos += sz_width;
            out.has_order = (flags & 0x04) != 0;
            self.slice(pos, chunk0_sz)?;
            self.parse_v2_messages(pos, pos + chunk0_sz, &mut out, 0)?;
        } else {
            // Version 1 Object Header
            let ver = self.byte(base)?;
            if ver != 1 {
                return Err(Kind::File.error(format!("unsupported HDF5 OHDR version {ver}")));
            }
            let hdr_size = self.u32_at(base + 8)? as usize;
            // OHDR v1 header is 16 bytes (12 bytes fields + 4 bytes padding to 8-byte boundary)
            self.parse_v1_messages(base + 16, base + 16 + hdr_size, &mut out, 0)?;
        }
        Ok(out)
    }

    /// Collect `(name, child_ohdr_addr)` children of a group (both v1 symbol table and v2 links).
    fn group_children(&self, addr: u64) -> Result<Vec<(String, u64)>, Error> {
        let oh = self.parse_ohdr(addr)?;
        let mut children = oh.links;
        if let Some((btree_addr, heap_addr)) = oh.symtab {
            let heap_data_addr = self.local_heap_data_addr(heap_addr)?;
            self.collect_symtab_btree(btree_addr, heap_data_addr, &mut children, 0)?;
        }
        Ok(children)
    }

    fn local_heap_data_addr(&self, heap_addr: u64) -> Result<u64, Error> {
        let base = heap_addr as usize;
        if self.slice(base, 4)? != b"HEAP" {
            return Err(Kind::File.error("invalid HDF5 local HEAP signature"));
        }
        // HEAP header: sig(4) + ver(1) + res(3) + data_seg_sz(len) + free_list(len) + data_addr(off)
        self.read_addr(base + 8 + 2 * self.len_sz)
    }

    fn collect_symtab_btree(
        &self,
        node_addr: u64,
        heap_data_addr: u64,
        out: &mut Vec<(String, u64)>,
        depth: usize,
    ) -> Result<(), Error> {
        if depth > MAX_HDF5_DEPTH {
            return Err(Kind::File.error("HDF5 group B-tree nesting exceeds limit"));
        }
        self.visit_once(node_addr)?;
        let base = node_addr as usize;
        if self.slice(base, 4)? != b"TREE" {
            return Err(Kind::File.error("invalid HDF5 group TREE signature"));
        }
        let node_type = self.byte(base + 4)?;
        let node_level = self.byte(base + 5)?;
        let entries_used = self.u16_at(base + 6)? as usize;
        if node_type != 0 {
            return Err(Kind::File.error("expected group B-tree node type 0"));
        }
        // TREE header: sig(4) + type(1) + level(1) + used(2) + left(off) + right(off)
        let mut pos = base + 8 + 2 * self.off_sz;
        for _ in 0..entries_used {
            pos += self.len_sz; // key (local heap offset)
            let child = self.read_addr(pos)?;
            pos += self.off_sz;
            if node_level == 0 {
                // Leaf points to SNOD (Symbol Table Node)
                self.visit_once(child)?;
                let sb = child as usize;
                if self.slice(sb, 4)? != b"SNOD" {
                    return Err(Kind::File.error("invalid HDF5 SNOD signature"));
                }
                let n_sym = self.u16_at(sb + 6)? as usize;
                let mut sp = sb + 8;
                let entry_sz = 2 * self.off_sz + 8 + 16;
                for _ in 0..n_sym {
                    let name_off = self.read_addr(sp)?;
                    let obj_addr = self.read_addr(sp + self.off_sz)?;
                    let name = self.read_cstr(heap_data_addr.saturating_add(name_off) as usize)?;
                    out.push((name, obj_addr));
                    sp += entry_sz;
                }
            } else {
                self.collect_symtab_btree(child, heap_data_addr, out, depth + 1)?;
            }
        }
        Ok(())
    }

    fn checked_dataset_bytes(&self, n_elems: usize, elem_size: usize) -> Result<usize, Error> {
        let total = n_elems
            .checked_mul(elem_size)
            .ok_or_else(|| Kind::File.error("HDF5 dataset byte size overflow"))?;
        if total > MAX_HDF5_ALLOC_BYTES || total > self.bytes.len().saturating_mul(2).max(65_536) {
            return Err(Kind::File.error("HDF5 dataset size exceeds file bounds"));
        }
        Ok(total)
    }

    /// Read raw byte buffer of a 1D dataset (compact, contiguous, or uncompressed chunked v1/v4).
    fn read_dataset_bytes(&self, oh: &ParsedOhdr, elem_size_hint: usize) -> Result<Vec<u8>, Error> {
        let n_elems_u64 = oh.dataspace_len.unwrap_or(0);
        let n_elems = usize::try_from(n_elems_u64)
            .map_err(|_| Kind::File.error("HDF5 dataspace length overflow"))?;
        match oh.layout.as_ref() {
            Some(DataLayout::Compact(v)) => Ok(v.clone()),
            Some(DataLayout::Contiguous { addr, size }) => {
                if self.is_undef(*addr) || *size == 0 {
                    let total = self.checked_dataset_bytes(n_elems, elem_size_hint)?;
                    return Ok(vec![0u8; total]);
                }
                let sz = usize::try_from(*size)
                    .map_err(|_| Kind::File.error("HDF5 contiguous size overflow"))?;
                Ok(self.slice(*addr as usize, sz)?.to_vec())
            }
            Some(DataLayout::ChunkedV1 { btree_addr, chunk_elems, elem_size }) => {
                let es = *elem_size as usize;
                let ce = (*chunk_elems as usize).max(1);
                let total = self.checked_dataset_bytes(n_elems, es)?;
                let mut buf = vec![0u8; total];
                if !self.is_undef(*btree_addr) && n_elems > 0 {
                    self.collect_chunk_btree(*btree_addr, ce, es, n_elems, &mut buf, 0)?;
                }
                Ok(buf)
            }
            Some(DataLayout::ChunkedV4 { idx_type, addr, chunk_elems }) => {
                let es = elem_size_hint;
                let ce = (*chunk_elems as usize).max(1);
                let total = self.checked_dataset_bytes(n_elems, es)?;
                let mut buf = vec![0u8; total];
                if self.is_undef(*addr) || n_elems == 0 {
                    return Ok(buf);
                }
                match *idx_type {
                    1 | 2 => {
                        // Single chunk or Implicit contiguous chunks
                        let stored = ce
                            .checked_mul(es)
                            .and_then(|bytes| bytes.checked_mul(n_elems.div_ceil(ce)))
                            .ok_or_else(|| Kind::File.error("HDF5 chunk size overflow"))?;
                        let raw = self.slice(*addr as usize, stored)?;
                        let copy = buf.len().min(raw.len());
                        buf[..copy].copy_from_slice(&raw[..copy]);
                    }
                    3 => {
                        // Fixed Array (`FAHD` -> `FADB`)
                        let base = *addr as usize;
                        if self.slice(base, 4)? != b"FAHD" {
                            return Err(Kind::File.error("invalid HDF5 FAHD signature"));
                        }
                        // FAHD: sig(4)+ver(1)+client_id(1)+elem_sz(1)+page_bits(1)+max_nelmts(len_sz)+dblk_addr(off_sz)
                        let client_id = self.byte(base + 5)?;
                        if client_id != 0 {
                            return Err(Kind::Refused
                                .error("compressed HDF5 Fixed Array chunks are not supported"));
                        }
                        // A longer array is split into pages with their own checksums.
                        let page_bits = u32::from(self.byte(base + 7)?);
                        let n_chunks = n_elems.div_ceil(ce);
                        if 1usize.checked_shl(page_bits).is_some_and(|page| n_chunks > page) {
                            return Err(Kind::Refused
                                .error("paged HDF5 Fixed Array chunks are not supported"));
                        }
                        let dblk_addr = self.read_addr(base + 8 + self.len_sz)?;
                        if !self.is_undef(dblk_addr) {
                            let db = dblk_addr as usize;
                            if self.slice(db, 4)? != b"FADB" {
                                return Err(Kind::File.error("invalid HDF5 FADB signature"));
                            }
                            // FADB: sig(4)+ver(1)+client_id(1)+hdr_addr(off_sz)+[chunk_addrs]
                            let mut p = db + 6 + self.off_sz;
                            for ci in 0..n_chunks {
                                let ca = self.read_addr(p)?;
                                p += self.off_sz;
                                if !self.is_undef(ca) {
                                    let start = ci * ce;
                                    let take = ce.min(n_elems.saturating_sub(start));
                                    let raw = self.slice(ca as usize, take * es)?;
                                    buf[start * es..start * es + take * es].copy_from_slice(raw);
                                }
                            }
                        }
                    }
                    4 => {
                        // Extensible Array (`EAHD` -> `EAIB` -> direct + `EADB` data blocks)
                        self.read_extensible_array(*addr, ce, es, n_elems, &mut buf)?;
                    }
                    other => {
                        return Err(Kind::Refused
                            .error(format!("unsupported HDF5 v4 chunk index type {other}")));
                    }
                }
                Ok(buf)
            }
            None => Err(Kind::File.error("HDF5 dataset missing data layout message")),
        }
    }

    fn read_extensible_array(
        &self,
        hdr_addr: u64,
        chunk_elems: usize,
        elem_size: usize,
        total_elems: usize,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        let base = hdr_addr as usize;
        if self.slice(base, 4)? != b"EAHD" {
            return Err(Kind::File.error("invalid HDF5 EAHD signature"));
        }
        let client_id = self.byte(base + 5)?;
        if client_id != 0 {
            return Err(
                Kind::Refused.error("compressed HDF5 Extensible Array chunks are not supported")
            );
        }
        let idx_blk_nelmts = self.byte(base + 8)? as usize;
        let dblk_min_nelmts = self.byte(base + 9)? as usize;
        let sblk_min_ptrs = self.byte(base + 10)? as usize;
        let max_nelmts_bits = self.byte(base + 7)? as usize;
        // 6 len_sz stats follow byte 12, then idx_blk_addr(off_sz)
        let idx_blk_addr = self.read_addr(base + 12 + 6 * self.len_sz)?;
        if self.is_undef(idx_blk_addr) {
            return Ok(());
        }
        let ib = idx_blk_addr as usize;
        if self.slice(ib, 4)? != b"EAIB" {
            return Err(Kind::File.error("invalid HDF5 EAIB signature"));
        }
        let n_chunks = total_elems.div_ceil(chunk_elems);
        let mut p = ib + 6 + self.off_sz;
        let mut copy_chunk = |ci: usize, ca: u64| -> Result<(), Error> {
            if ci < n_chunks && !self.is_undef(ca) {
                let start = ci * chunk_elems;
                let take = chunk_elems.min(total_elems.saturating_sub(start));
                let raw = self.slice(ca as usize, take * elem_size)?;
                dst[start * elem_size..start * elem_size + take * elem_size].copy_from_slice(raw);
            }
            Ok(())
        };
        // 1. Direct chunk addresses in EAIB
        for ci in 0..idx_blk_nelmts {
            let ca = self.read_addr(p)?;
            p += self.off_sz;
            copy_chunk(ci, ca)?;
        }
        if n_chunks <= idx_blk_nelmts {
            return Ok(());
        }
        // 2. Direct data-block pointers in EAIB (2 * sblk_min_ptrs pointers, alternating sizes)
        let ndblk_ptrs = 2 * sblk_min_ptrs;
        let blk_off_sz = max_nelmts_bits.div_ceil(8).max(1);
        let mut cur_ci = idx_blk_nelmts;
        for di in 0..ndblk_ptrs {
            let db_addr = self.read_addr(p)?;
            p += self.off_sz;
            let db_nelmts = 1usize
                .checked_shl(di as u32 / 2)
                .and_then(|many| many.checked_mul(dblk_min_nelmts))
                .and_then(|n| cur_ci.checked_add(n).map(|_| n))
                .ok_or_else(|| Kind::File.error("HDF5 extensible array size overflow"))?;
            if cur_ci >= n_chunks {
                return Ok(());
            }
            if !self.is_undef(db_addr) {
                let db = db_addr as usize;
                if self.slice(db, 4)? != b"EADB" {
                    return Err(Kind::File.error("invalid HDF5 EADB signature"));
                }
                let mut dp = db + 6 + self.off_sz + blk_off_sz;
                for k in 0..db_nelmts.min(n_chunks - cur_ci) {
                    let ca = self.read_addr(dp)?;
                    dp += self.off_sz;
                    copy_chunk(cur_ci + k, ca)?;
                }
            }
            cur_ci += db_nelmts;
        }
        if cur_ci < n_chunks {
            return Err(Kind::Refused.error(format!(
                "vlab reads {cur_ci} of the {n_chunks} chunks of this HDF5 file; save it with \
                 larger chunks"
            )));
        }
        Ok(())
    }

    fn collect_chunk_btree(
        &self,
        node_addr: u64,
        chunk_elems: usize,
        elem_size: usize,
        total_elems: usize,
        dst: &mut [u8],
        depth: usize,
    ) -> Result<(), Error> {
        if depth > MAX_HDF5_DEPTH {
            return Err(Kind::File.error("HDF5 chunk B-tree nesting exceeds limit"));
        }
        self.visit_once(node_addr)?;
        let base = node_addr as usize;
        if self.slice(base, 4)? != b"TREE" {
            return Err(Kind::File.error("invalid HDF5 chunk TREE signature"));
        }
        let node_type = self.byte(base + 4)?;
        let node_level = self.byte(base + 5)?;
        let entries_used = self.u16_at(base + 6)? as usize;
        if node_type != 1 {
            return Err(Kind::File.error("expected chunk B-tree node type 1"));
        }
        // Key for 1D chunked dataset: chunk_size(4) + filter_mask(4) + coord0(8) + trailing_zero(8) = 24 bytes
        let mut pos = base + 8 + 2 * self.off_sz;
        for _ in 0..entries_used {
            let chunk_nbytes = self.u32_at(pos)? as usize;
            let _filter_mask = self.u32_at(pos + 4)?;
            let start_elem = self.u64_at(pos + 8)? as usize;
            pos += 24; // 4 + 4 + 2*8 for 1D dataset (rank + 1 = 2 coordinates)
            let child_addr = self.read_addr(pos)?;
            pos += self.off_sz;
            if node_level == 0 {
                let chunk_data = self.slice(child_addr as usize, chunk_nbytes)?;
                let copy_elems = chunk_elems.min(total_elems.saturating_sub(start_elem));
                let copy_bytes = (copy_elems * elem_size).min(chunk_data.len());
                if let Some(target) = dst.get_mut(
                    start_elem.saturating_mul(elem_size)
                        ..start_elem.saturating_mul(elem_size).saturating_add(copy_bytes),
                ) {
                    target.copy_from_slice(&chunk_data[..copy_bytes]);
                }
            } else {
                self.collect_chunk_btree(
                    child_addr,
                    chunk_elems,
                    elem_size,
                    total_elems,
                    dst,
                    depth + 1,
                )?;
            }
        }
        Ok(())
    }

    fn parse_vlen_ref(&self, rec: &[u8]) -> Result<(u32, u64, u32), Error> {
        let need = 4 + self.off_sz + 4;
        if rec.len() < need {
            return Err(Kind::File.error("truncated HDF5 vlen reference"));
        }
        let seq_len = u32::from_le_bytes(rec[0..4].try_into().unwrap());
        let addr = self.read_var_slice(rec, 4, self.off_sz)?;
        let idx = u32::from_le_bytes(rec[4 + self.off_sz..need].try_into().unwrap());
        Ok((seq_len, addr, idx))
    }
}

/// Compute byte length of an HDF5 datatype message starting at `pos` inside `dt`.
fn hdf5_datatype_msg_len(dt: &[u8], pos: usize, depth: usize) -> Option<usize> {
    if depth > MAX_HDF5_DEPTH || pos + 8 > dt.len() {
        return None;
    }
    let b0 = dt[pos];
    let ver = b0 >> 4;
    let class = b0 & 0x0f;
    let size = u32::from_le_bytes(dt[pos + 4..pos + 8].try_into().ok()?) as usize;
    let mut cur = pos + 8;
    match class {
        0 => cur += 4,  // Fixed-point: bit offset (2) + bit precision (2)
        1 => cur += 12, // Floating-point: 6 * u16 / u32 properties
        2 => cur += 2,  // Time: bit precision (2)
        3 => {}         // String: no properties
        4 => cur += 4,  // Bitfield: bit offset (2) + bit precision (2)
        5 => {
            // Opaque: tag length in bitfield byte 1, padded to 8 bytes
            let tag_len = dt[pos + 1] as usize;
            cur += align8(tag_len);
        }
        6 => {
            // Compound (v1, v2, v3)
            let n_members = u16::from_le_bytes([dt[pos + 1], dt[pos + 2]]) as usize;
            let off_width = if ver >= 3 {
                if size <= u8::MAX as usize {
                    1
                } else if size <= u16::MAX as usize {
                    2
                } else if size <= 0x00ff_ffff {
                    3
                } else {
                    4
                }
            } else {
                4
            };
            for _ in 0..n_members {
                let nul = dt.get(cur..)?.iter().position(|&b| b == 0)?;
                cur += if ver >= 3 { nul + 1 } else { align8(nul + 1) };
                cur += off_width;
                if ver == 1 {
                    cur += 28; // dim(1)+res(3)+perm(4)+res(4)+dim_sizes(16)
                }
                let sub = hdf5_datatype_msg_len(dt, cur, depth + 1)?;
                cur += sub;
            }
        }
        7 => {} // Reference
        8 => {
            // Enumerated: base type + n_members names + n_members values
            let n_members = u16::from_le_bytes([dt[pos + 1], dt[pos + 2]]) as usize;
            let sub = hdf5_datatype_msg_len(dt, cur, depth + 1)?;
            cur += sub;
            for _ in 0..n_members {
                let nul = dt.get(cur..)?.iter().position(|&b| b == 0)?;
                cur += if ver >= 3 { nul + 1 } else { align8(nul + 1) };
            }
            cur += n_members.checked_mul(size)?;
        }
        9 => {
            // Variable-Length: base datatype follows immediately
            let sub = hdf5_datatype_msg_len(dt, cur, depth + 1)?;
            cur += sub;
        }
        10 => {
            // Array (v2 has 3 reserved bytes + permutation indices; v3 omits them)
            let ndim = *dt.get(cur)? as usize;
            cur += 1;
            if ver == 2 {
                cur += 3 + ndim * 8;
            } else {
                cur += ndim * 4;
            }
            let sub = hdf5_datatype_msg_len(dt, cur, depth + 1)?;
            cur += sub;
        }
        _ => return None,
    }
    (cur <= dt.len()).then_some(cur - pos)
}

/// Extract `(rec_size, head_off, traj_off, data_off)` from an HDF5 Compound Datatype message.
/// Handles both packed 372-byte records (`vlab`) and 8-byte C-aligned 376-byte records written by
/// `libismrmrd` / `siemens_to_ismrmrd` (`head@0`, `traj@344`, `data@360`).
fn parse_compound_acq_layout(dt: &[u8]) -> Option<(usize, usize, usize, usize)> {
    if dt.len() < 8 || (dt[0] & 0x0f) != 6 {
        return None;
    }
    let ver = dt[0] >> 4;
    let n_members = u16::from_le_bytes([dt[1], dt[2]]) as usize;
    let total_size = u32::from_le_bytes(dt[4..8].try_into().ok()?) as usize;
    let off_width = if ver >= 3 {
        if total_size <= u8::MAX as usize {
            1
        } else if total_size <= u16::MAX as usize {
            2
        } else if total_size <= 0x00ff_ffff {
            3
        } else {
            4
        }
    } else {
        4
    };
    let mut cur = 8usize;
    let mut head_off = None;
    let mut traj_off = None;
    let mut data_off = None;
    for _ in 0..n_members {
        let nul = dt.get(cur..)?.iter().position(|&b| b == 0)?;
        let name = std::str::from_utf8(&dt[cur..cur + nul]).ok()?;
        cur += if ver >= 3 { nul + 1 } else { align8(nul + 1) };
        if cur + off_width > dt.len() {
            return None;
        }
        let mut off = 0usize;
        for b in 0..off_width {
            off |= (dt[cur + b] as usize) << (8 * b);
        }
        cur += off_width;
        if ver == 1 {
            cur += 28;
        }
        match name {
            "head" => head_off = Some(off),
            "traj" => traj_off = Some(off),
            "data" => data_off = Some(off),
            _ => {}
        }
        let sub = hdf5_datatype_msg_len(dt, cur, 0)?;
        cur += sub;
    }
    Some((total_size, head_off?, traj_off?, data_off?))
}

/// Deserialize an HDF5 ISMRMRD `.h5` file (written by `vlab`, `h5py`, `ismrmrd`, or `KomaMRI.jl`)
/// directly into an [`IsmrmrdDataset`].
pub fn from_hdf5_bytes(bytes: &[u8]) -> Result<IsmrmrdDataset, Error> {
    if bytes.len() < 48 || bytes[..8] != HDF5_SIG {
        return Err(Kind::File.error("not a valid HDF5 file (missing HDF5 magic signature)"));
    }
    let sb_ver = bytes[8];
    let (off_sz, len_sz, root_addr) = match sb_ver {
        0 | 1 => {
            if bytes.len() < 96 {
                return Err(Kind::File.error("truncated HDF5 v0/v1 superblock"));
            }
            let off_sz = bytes[13] as usize;
            let len_sz = bytes[14] as usize;
            let base_end = if sb_ver == 0 { 24 } else { 28 };
            let r_tmp = H5Reader::new(bytes, off_sz, len_sz)?;
            // v0/v1: base_addr, freespace_addr, eof_addr, driver_info_addr
            let eof_addr = r_tmp.read_addr(base_end + 2 * off_sz)?;
            if !r_tmp.is_undef(eof_addr) && eof_addr as usize > bytes.len() {
                return Err(Kind::File.error("truncated HDF5 file (EOF exceeds file length)"));
            }
            let root_entry_off = base_end + 4 * off_sz;
            let root_ohdr = r_tmp.read_addr(root_entry_off + off_sz)?;
            (off_sz, len_sz, root_ohdr)
        }
        2 | 3 => {
            let off_sz = bytes[9] as usize;
            let len_sz = bytes[10] as usize;
            let sb_end = 12 + 4 * off_sz;
            if bytes.len() < sb_end + 4 {
                return Err(Kind::File.error("truncated HDF5 v2/v3 superblock"));
            }
            let expected_cksum = u32::from_le_bytes(bytes[sb_end..sb_end + 4].try_into().unwrap());
            if lookup3(&bytes[..sb_end]) != expected_cksum {
                return Err(Kind::File.error("HDF5 superblock checksum mismatch"));
            }
            let r_tmp = H5Reader::new(bytes, off_sz, len_sz)?;
            // v2/v3: sig(8)+ver(1)+off(1)+len(1)+flags(1)+base(off)+ext(off)+eof(off)+root(off)
            let eof_addr = r_tmp.read_addr(12 + 2 * off_sz)?;
            if !r_tmp.is_undef(eof_addr) && eof_addr as usize > bytes.len() {
                return Err(Kind::File.error("truncated HDF5 file (EOF exceeds file length)"));
            }
            let root_ohdr = r_tmp.read_addr(12 + 3 * off_sz)?;
            (off_sz, len_sz, root_ohdr)
        }
        other => {
            return Err(Kind::File.error(format!("unsupported HDF5 superblock version {other}")));
        }
    };
    let reader = H5Reader::new(bytes, off_sz, len_sz)?;

    // Locate `/dataset` (or first group containing `xml` & `data`)
    let root_children = reader.group_children(root_addr)?;
    let ds_addr = root_children
        .iter()
        .find(|(name, _)| name == "dataset")
        .or_else(|| root_children.first())
        .map(|(_, a)| *a)
        .ok_or_else(|| Kind::File.error("HDF5 ISMRMRD file has no /dataset group"))?;
    let ds_children = reader.group_children(ds_addr)?;

    let xml_addr = ds_children
        .iter()
        .find(|(name, _)| name == "xml")
        .map(|(_, a)| *a)
        .ok_or_else(|| Kind::File.error("HDF5 ISMRMRD /dataset missing 'xml' dataset"))?;
    let data_addr = ds_children
        .iter()
        .find(|(name, _)| name == "data")
        .map(|(_, a)| *a)
        .ok_or_else(|| Kind::File.error("HDF5 ISMRMRD /dataset missing 'data' dataset"))?;

    // Read `/dataset/xml` (vlen UTF-8 string or fixed-length string)
    let xml_oh = reader.parse_ohdr(xml_addr)?;
    let xml_is_vlen =
        xml_oh.datatype.as_deref().is_some_and(|dt| !dt.is_empty() && (dt[0] & 0x0f) == 9);
    let vlen_ref_sz = 4 + off_sz + 4;
    let xml_raw = reader.read_dataset_bytes(&xml_oh, vlen_ref_sz)?;
    let xml_header = if xml_is_vlen {
        let (slen, gaddr, gidx) = reader.parse_vlen_ref(&xml_raw)?;
        if slen == 0 || gidx == 0 {
            String::new()
        } else {
            let obj = reader.read_gcol_object(gaddr, gidx)?;
            let take = (slen as usize).min(obj.len());
            let trimmed = &obj[..take];
            let end = trimmed.iter().position(|&b| b == 0).unwrap_or(trimmed.len());
            String::from_utf8(trimmed[..end].to_vec())
                .map_err(|_| Kind::File.error("non-UTF8 ISMRMRD XML in HDF5"))?
        }
    } else {
        let end = xml_raw.iter().position(|&b| b == 0).unwrap_or(xml_raw.len());
        String::from_utf8(xml_raw[..end].to_vec())
            .map_err(|_| Kind::File.error("non-UTF8 ISMRMRD XML in HDF5"))?
    };

    // Read `/dataset/data` using the compound datatype's true record size and member offsets
    // (handles both packed 372-byte records and 8-byte C-aligned 376-byte `libismrmrd` records).
    let data_oh = reader.parse_ohdr(data_addr)?;
    let n_acq = data_oh.dataspace_len.unwrap_or(0) as usize;
    let default_rec_sz = ACQ_HEADER_BYTES + 2 * vlen_ref_sz;
    let (rec_sz, head_off, traj_off, data_off) = data_oh
        .datatype
        .as_deref()
        .and_then(parse_compound_acq_layout)
        .unwrap_or((default_rec_sz, 0, ACQ_HEADER_BYTES, ACQ_HEADER_BYTES + vlen_ref_sz));
    if head_off + ACQ_HEADER_BYTES > rec_sz
        || traj_off + vlen_ref_sz > rec_sz
        || data_off + vlen_ref_sz > rec_sz
    {
        return Err(Kind::File.error("invalid HDF5 ISMRMRD compound member offsets"));
    }
    let data_raw = reader.read_dataset_bytes(&data_oh, rec_sz)?;
    let need_bytes = n_acq
        .checked_mul(rec_sz)
        .ok_or_else(|| Kind::File.error("HDF5 ISMRMRD acquisition record count overflow"))?;
    if data_raw.len() < need_bytes {
        return Err(Kind::File.error("truncated HDF5 ISMRMRD /dataset/data records"));
    }

    let mut acquisitions = Vec::with_capacity(n_acq);
    for i in 0..n_acq {
        let rec = &data_raw[i * rec_sz..(i + 1) * rec_sz];
        let hdr: [u8; ACQ_HEADER_BYTES] =
            rec[head_off..head_off + ACQ_HEADER_BYTES].try_into().unwrap();
        let mut acq = IsmrmrdAcquisition::decode_header(&hdr)?;

        let (tlen, taddr, tidx) = reader.parse_vlen_ref(&rec[traj_off..traj_off + vlen_ref_sz])?;
        let traj = if tlen == 0 || tidx == 0 {
            Vec::new()
        } else {
            let raw_t = reader.read_gcol_object(taddr, tidx)?;
            let n_f = (tlen as usize).min(raw_t.len() / 4);
            (0..n_f)
                .map(|k| f32::from_le_bytes(raw_t[k * 4..k * 4 + 4].try_into().unwrap()))
                .collect()
        };

        let (dlen, daddr, didx) = reader.parse_vlen_ref(&rec[data_off..data_off + vlen_ref_sz])?;
        let data = if dlen == 0 || didx == 0 {
            Vec::new()
        } else {
            let raw_d = reader.read_gcol_object(daddr, didx)?;
            let n_c = ((dlen as usize) / 2).min(raw_d.len() / 8);
            (0..n_c)
                .map(|k| {
                    let re = f32::from_le_bytes(raw_d[k * 8..k * 8 + 4].try_into().unwrap());
                    let im = f32::from_le_bytes(raw_d[k * 8 + 4..k * 8 + 8].try_into().unwrap());
                    [re, im]
                })
                .collect()
        };

        if (traj.len(), data.len()) != acq.payload_len() {
            return Err(Kind::File.error(format!(
                "ISMRMRD acquisition {i}: samples or trajectory do not match the header"
            )));
        }
        (acq.traj, acq.data) = (traj, data);
        acquisitions.push(acq);
    }

    Ok(IsmrmrdDataset { xml_header, acquisitions })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ismrmrd::IsmrmrdHeader;

    fn sample_dataset() -> IsmrmrdDataset {
        let hdr = IsmrmrdHeader {
            field_t: 7.0,
            nucleus: "1H".into(),
            matrix_size: [16, 16, 1],
            fov_mm: [200.0, 200.0, 5.0],
            receiver_channels: 2,
            sequence_name: "gre_test".into(),
        };
        let acq0 = IsmrmrdAcquisition {
            scan_counter: 1,
            flags: 1 << 6,
            number_of_samples: 4,
            active_channels: 2,
            trajectory_dimensions: 3,
            sample_time_us: 12.5,
            kspace_encode_step_1: 0,
            kspace_encode_step_2: 0,
            center_sample: 2,
            traj: vec![-10.0, -5.0, 0.0, -5.0, -5.0, 0.0, 0.0, -5.0, 0.0, 5.0, -5.0, 0.0],
            data: vec![
                [1.0, -0.5],
                [2.0, 0.25],
                [-1.5, 3.0],
                [0.125, -0.75],
                [0.5, 1.5],
                [-2.25, 0.0],
                [0.0, -1.0],
                [4.0, 2.0],
            ],
            ..Default::default()
        };
        let acq1 = IsmrmrdAcquisition {
            scan_counter: 2,
            flags: 0,
            number_of_samples: 4,
            active_channels: 2,
            trajectory_dimensions: 0,
            sample_time_us: 12.5,
            kspace_encode_step_1: 1,
            kspace_encode_step_2: 0,
            slice: 1,
            center_sample: 2,
            traj: Vec::new(),
            data: vec![
                [0.25, 0.5],
                [-0.5, 0.25],
                [1.0, 1.0],
                [-1.0, -1.0],
                [2.0, -2.0],
                [0.0, 0.0],
                [3.5, 0.5],
                [-0.25, 1.25],
            ],
            ..Default::default()
        };
        IsmrmrdDataset { xml_header: hdr.to_xml(), acquisitions: vec![acq0, acq1] }
    }

    #[test]
    fn hdf5_ismrmrd_pure_rust_round_trip() {
        let ds = sample_dataset();
        let bytes = to_hdf5_bytes(&ds).expect("write HDF5");
        assert!(bytes.starts_with(&HDF5_SIG));
        let back = from_hdf5_bytes(&bytes).expect("read HDF5");
        assert_eq!(back.xml_header, ds.xml_header);
        assert_eq!(back.acquisitions.len(), ds.acquisitions.len());
        for (a, b) in ds.acquisitions.iter().zip(&back.acquisitions) {
            assert_eq!(a.scan_counter, b.scan_counter);
            assert_eq!(a.flags, b.flags);
            assert_eq!(a.number_of_samples, b.number_of_samples);
            assert_eq!(a.active_channels, b.active_channels);
            assert_eq!(a.trajectory_dimensions, b.trajectory_dimensions);
            assert_eq!(a.sample_time_us, b.sample_time_us);
            assert_eq!(a.kspace_encode_step_1, b.kspace_encode_step_1);
            assert_eq!(a.kspace_encode_step_2, b.kspace_encode_step_2);
            assert_eq!(a.slice, b.slice);
            assert_eq!(a.traj, b.traj);
            assert_eq!(a.data, b.data);
        }
    }

    #[test]
    fn hdf5_ismrmrd_rejects_corrupted_or_truncated_files() {
        assert!(from_hdf5_bytes(b"not an hdf5 file").is_err());
        assert!(from_hdf5_bytes(&HDF5_SIG).is_err());
        let ds = sample_dataset();
        let bytes = to_hdf5_bytes(&ds).unwrap();
        // Truncating at various points must return Err without panicking.
        for cut in [8, 20, 64, bytes.len() / 2, bytes.len() - 4] {
            assert!(from_hdf5_bytes(&bytes[..cut]).is_err(), "cut={cut}");
        }
        // Corrupting the magic breaks parsing cleanly.
        let mut bad = bytes.clone();
        bad[0] ^= 0xff;
        assert!(from_hdf5_bytes(&bad).is_err());

        // Adversarial OOM-bomb test: forge huge dataspace_len in `/dataset/data` OHDR -> must Err, never OOM!
        // Find the 1D dataspace message for `/dataset/data` (`n_acq = 2` -> 02 00 00 00 00 00 00 00)
        // and replace with 1_000_000_000.
        let needle = [2u8, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0];
        if let Some(pos) = bytes.windows(needle.len()).position(|w| w == needle) {
            let mut oom = bytes.clone();
            oom[pos + 4..pos + 12].copy_from_slice(&1_000_000_000u64.to_le_bytes());
            assert!(from_hdf5_bytes(&oom).is_err(), "OOM dataspace_len bomb must be refused");
        }
    }

    /// An object of `2^64 - 16` bytes brought the walk through the heap back to where it was, and
    /// the reader never returned.
    #[test]
    fn heap_object_larger_than_its_heap_is_refused() {
        let mut bytes = to_hdf5_bytes(&sample_dataset()).unwrap();
        let heap = bytes.windows(4).position(|w| w == b"GCOL").unwrap();
        // Another first object, so that the wanted one is looked for behind it.
        bytes[heap + 16] = 200;
        bytes[heap + 24..heap + 32].copy_from_slice(&(u64::MAX - 15).to_le_bytes());
        let refused = from_hdf5_bytes(&bytes).unwrap_err();
        assert!(refused.to_string().contains("past the end of its heap"), "{refused}");
    }

    /// Any damaged byte or lost end gives an answer or an error, never a panic or a loop.
    #[test]
    fn damaged_files_never_panic() {
        let bytes = to_hdf5_bytes(&sample_dataset()).unwrap();
        for at in 0..bytes.len() {
            for value in [0, 1, 0x7f, 0xff, bytes[at] ^ 0x10] {
                let mut bad = bytes.clone();
                bad[at] = value;
                if at < 44 {
                    let sum = lookup3(&bad[..44]);
                    bad[44..48].copy_from_slice(&sum.to_le_bytes());
                }
                let _ = from_hdf5_bytes(&bad);
            }
            for width in [2, 4, 8] {
                let mut bad = bytes.clone();
                let end = (at + width).min(bytes.len());
                bad[at..end].fill(0xff);
                let _ = from_hdf5_bytes(&bad);
            }
            assert!(from_hdf5_bytes(&bytes[..at]).is_err());
        }
        let mrd = sample_dataset().to_mrd_bytes();
        for at in 0..mrd.len() {
            let mut bad = mrd.clone();
            bad[at] = 0xff;
            let _ = IsmrmrdDataset::from_mrd_bytes(&bad);
            let _ = IsmrmrdDataset::from_mrd_bytes(&mrd[..at]);
        }
    }

    #[test]
    fn a_header_that_continues_in_itself_is_refused() {
        let mut bytes = vec![0u8; 64];
        // Version 1 messages: two continuations that both point at this block.
        for at in [0, 24] {
            bytes[at..at + 4].copy_from_slice(&[0x10, 0, 16, 0]);
            bytes[at + 16..at + 24].copy_from_slice(&48u64.to_le_bytes());
        }
        let reader = H5Reader::new(&bytes, 8, 8).unwrap();
        let refused = reader.parse_continuation(0, 48, &mut ParsedOhdr::default(), 0).unwrap_err();
        assert!(refused.to_string().contains("linked twice"), "{refused}");
    }

    #[test]
    fn hdf5_ismrmrd_parses_c_aligned_376_byte_compound_layout() {
        // Regression test for real `siemens_to_ismrmrd` / `libismrmrd` HDF5 files, where C struct
        // alignment places 4 bytes of padding after the 340-byte `head` (total 376 bytes:
        // `head@0`, `traj@344`, `data@360`) instead of `vlab`'s packed 372-byte layout.
        let f32_t = dt_f32();
        let vlen_f32 = dt_vlen_seq(&f32_t);
        let c_aligned_dt = dt_compound(
            376,
            &[
                ("head", 0, dt_ismrmrd_head()),
                ("traj", 344, vlen_f32.clone()),
                ("data", 360, vlen_f32),
            ],
        );
        assert_eq!(parse_compound_acq_layout(&c_aligned_dt), Some((376, 0, 344, 360)));

        // Also verify HDF5 Compound v2 (8-byte padded member names, 4-byte offsets) as emitted by
        // libhdf5 1.8 / siemens_to_ismrmrd.
        let dt_v2 = {
            let f32_t = dt_f32();
            let vlen_f32 = dt_vlen_seq(&f32_t);
            let mut p = vec![0x26, 3, 0, 0]; // version 2 | class 6, 3 members
            p.extend_from_slice(&376u32.to_le_bytes());
            for (name, off, sub) in [
                ("head", 0u32, dt_ismrmrd_head()),
                ("traj", 344u32, vlen_f32.clone()),
                ("data", 360u32, vlen_f32),
            ] {
                p.extend_from_slice(name.as_bytes());
                let pad = align8(name.len() + 1) - name.len();
                p.resize(p.len() + pad, 0);
                p.extend_from_slice(&off.to_le_bytes());
                p.extend_from_slice(&sub);
            }
            p
        };
        assert_eq!(parse_compound_acq_layout(&dt_v2), Some((376, 0, 344, 360)));
    }

    #[test]
    fn hdf5_rejects_truncated_chunked_v3_layout_and_size_overflow() {
        let reader = H5Reader::new(&[], 8, 8).unwrap();
        let mut out = ParsedOhdr::default();
        // 2-byte chunked v3 layout message (ver=3, class=2) missing ndim byte must not panic.
        assert!(reader.parse_message(0x08, &[3, 2], &mut out, 0).is_ok());
        assert!(out.layout.is_none());
        // 2-byte v1 layout message missing class byte must not panic.
        assert!(reader.parse_message(0x08, &[1, 1], &mut out, 0).is_ok());
        // v1 contiguous layout whose dimension product overflows u64 must return Err, not wrap/panic.
        let mut overflow_msg = vec![1u8, 3, 1, 0, 0, 0, 0, 0];
        overflow_msg.extend_from_slice(&0u64.to_le_bytes()); // addr
        overflow_msg.extend_from_slice(&u32::MAX.to_le_bytes());
        overflow_msg.extend_from_slice(&u32::MAX.to_le_bytes());
        overflow_msg.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(reader.parse_message(0x08, &overflow_msg, &mut out, 0).is_err());
    }
}
