//! Pure-Rust ISMRMRD (MRD v1.4/1.5) binary + XML dataset writer and reader for seamless
//! interoperability with Gadgetron, BART, MRIReco.jl, and KomaMRI.jl.
//!
//! Uses the official ISMRMRD binary layout:
//! - Standard `<ismrmrdHeader>` XML document (field strength, matrix size, FOV, nucleus, coils),
//! - Exact 340-byte little-endian `AcquisitionHeader` per readout line (version 1, flags,
//!   counters, sample/coil counts, dwell time, trajectory dimensions, geometry vectors),
//! - Interleaved complex `f32` trajectory and k-space sample payloads.
//!
//! Stream framing follows the MRD protocol (`ISMRMRD_MESSAGE_CONFIG_TEXT` = 2,
//! `ISMRMRD_MESSAGE_ISMRMRD_ACQUISITION` = 1008, `ISMRMRD_MESSAGE_CLOSE` = 4), allowing direct
//! streaming into Gadgetron or lossless conversion to HDF5 `.h5` via Python `ismrmrd`/`h5py`.

use crate::{ImagePhantom, ImageResult, LabelFilter};
use serde::{Deserialize, Serialize};
use vlab_primitives::error::{Error, Kind};

/// Official ISMRMRD stream message IDs (mrd / Gadgetron wire protocol).
pub const MSG_CONFIG_TEXT: u16 = 2;
pub const MSG_CLOSE: u16 = 4;
pub const MSG_ACQUISITION: u16 = 1008;

/// Official byte size of the C `ISMRMRD_AcquisitionHeader` struct (v1.4/1.5).
pub const ACQ_HEADER_BYTES: usize = 340;

/// Official ISMRMRD acquisition flag bitmasks (0-indexed bits per `ismrmrd.h`, 1-based bit `k` = `1 << (k - 1)`).
pub const ACQ_IS_NOISE_MEASUREMENT: u64 = 1 << 18;
pub const ACQ_IS_PARALLEL_CALIBRATION: u64 = 1 << 19;
pub const ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING: u64 = 1 << 20;
/// The line was read from high to low positions, as every second line of an EPI train.
pub const ACQ_IS_REVERSE: u64 = 1 << 21;
pub const ACQ_IS_NAVIGATION_DATA: u64 = 1 << 22;
pub const ACQ_IS_PHASECORR_DATA: u64 = 1 << 23;
pub const ACQ_IS_HPFEEDBACK_DATA: u64 = 1 << 25;
pub const ACQ_IS_DUMMYSCAN_DATA: u64 = 1 << 26;
pub const ACQ_IS_RTFEEDBACK_DATA: u64 = 1 << 27;
pub const ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA: u64 = 1 << 28;
pub const ACQ_IS_PHASE_STABILIZATION_REFERENCE: u64 = 1 << 29;
pub const ACQ_IS_PHASE_STABILIZATION: u64 = 1 << 30;

/// Readouts that measure something else than the image.
const NOT_FOR_THE_IMAGE: u64 = ACQ_IS_NAVIGATION_DATA
    | ACQ_IS_PHASECORR_DATA
    | ACQ_IS_HPFEEDBACK_DATA
    | ACQ_IS_DUMMYSCAN_DATA
    | ACQ_IS_RTFEEDBACK_DATA
    | ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA
    | ACQ_IS_PHASE_STABILIZATION_REFERENCE
    | ACQ_IS_PHASE_STABILIZATION;

/// Largest encoded matrix that a header may ask for.
const MAX_MATRIX_VOXELS: usize = 1 << 28;

/// Mark in `user_int[0]` ("VLAB") of a file that holds the time of its first sample in
/// `user_float[0]`: the seconds over which B0 has turned the signal.
const HAS_PHASE_TIME: i32 = 0x564c_4142;

/// Encoded and reconstructed matrix / FOV metadata parsed from `<ismrmrdHeader>` XML.
#[derive(Clone, Debug, PartialEq)]
pub struct IsmrmrdEncodingSpace {
    pub dims: [usize; 3],
    pub fov_m: [f64; 3],
    pub recon_dims: Option<[usize; 3]>,
    pub recon_fov_m: Option<[f64; 3]>,
}

fn xml_block<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)? + start;
    Some(&xml[start..end])
}

fn xml_xyz_f64(block: &str) -> Option<[f64; 3]> {
    let x = xml_block(block, "x")?.trim().parse::<f64>().ok()?;
    let y = xml_block(block, "y")?.trim().parse::<f64>().ok()?;
    let z = xml_block(block, "z")?.trim().parse::<f64>().ok()?;
    Some([x, y, z])
}

fn xml_xyz_usize(block: &str) -> Option<[usize; 3]> {
    let x = xml_block(block, "x")?.trim().parse::<usize>().ok()?;
    let y = xml_block(block, "y")?.trim().parse::<usize>().ok()?;
    let z = xml_block(block, "z")?.trim().parse::<usize>().ok()?;
    Some([x, y, z])
}

/// Minimal structured metadata matching the `<ismrmrdHeader>` XML schema.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IsmrmrdHeader {
    pub field_t: f64,
    pub nucleus: String,
    pub matrix_size: [usize; 3],
    pub fov_mm: [f64; 3],
    pub receiver_channels: usize,
    pub sequence_name: String,
}

impl IsmrmrdHeader {
    /// Render a standard-compliant `<ismrmrdHeader>` XML document.
    pub fn to_xml(&self) -> String {
        format!(
            concat!(
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n",
                "<ismrmrdHeader xmlns=\"http://www.ismrm.org/ISMRMRD\">\n",
                "  <experimentalConditions>\n",
                "    <H1resonanceFrequency_Hz>{}</H1resonanceFrequency_Hz>\n",
                "  </experimentalConditions>\n",
                "  <acquisitionSystemInformation>\n",
                "    <systemFieldStrength_T>{:.6}</systemFieldStrength_T>\n",
                "    <receiverChannels>{}</receiverChannels>\n",
                "  </acquisitionSystemInformation>\n",
                "  <encoding>\n",
                "    <encodedSpace>\n",
                "      <matrixSize><x>{}</x><y>{}</y><z>{}</z></matrixSize>\n",
                "      <fieldOfView_mm><x>{:.4}</x><y>{:.4}</y><z>{:.4}</z></fieldOfView_mm>\n",
                "    </encodedSpace>\n",
                "    <reconSpace>\n",
                "      <matrixSize><x>{}</x><y>{}</y><z>{}</z></matrixSize>\n",
                "      <fieldOfView_mm><x>{:.4}</x><y>{:.4}</y><z>{:.4}</z></fieldOfView_mm>\n",
                "    </reconSpace>\n",
                "    <trajectory>other</trajectory>\n",
                "  </encoding>\n",
                "  <sequenceParameters><sequence_type>{}</sequence_type></sequenceParameters>\n",
                "</ismrmrdHeader>\n"
            ),
            (self.field_t * vlab_primitives::GAMMA_HZ_PER_T).round() as i64,
            self.field_t,
            self.receiver_channels,
            self.matrix_size[0],
            self.matrix_size[1],
            self.matrix_size[2],
            self.fov_mm[0],
            self.fov_mm[1],
            self.fov_mm[2],
            self.matrix_size[0],
            self.matrix_size[1],
            self.matrix_size[2],
            self.fov_mm[0],
            self.fov_mm[1],
            self.fov_mm[2],
            self.sequence_name,
        )
    }
}

/// One ISMRMRD acquisition line (header + optional 3D trajectory + multi-coil complex samples).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct IsmrmrdAcquisition {
    pub scan_counter: u32,
    pub flags: u64,
    pub number_of_samples: u16,
    pub active_channels: u16,
    pub trajectory_dimensions: u16,
    pub sample_time_us: f32,
    pub kspace_encode_step_1: u16,
    pub kspace_encode_step_2: u16,
    pub average: u16,
    pub slice: u16,
    pub contrast: u16,
    /// Phase of the heart cycle.
    pub phase: u16,
    pub repetition: u16,
    pub set: u16,
    pub segment: u16,
    /// Samples at the start and at the end that do not belong to the line.
    pub discard_pre: u16,
    pub discard_post: u16,
    /// Sample at the centre of k-space, counted after turning a reversed line around.
    pub center_sample: u16,
    pub encoding_space_ref: u16,
    /// Time in seconds over which B0 has turned the signal of the first sample. Only files of
    /// `vlab` hold it.
    pub first_phase_time_s: Option<f32>,
    /// Optional flattened trajectory `[sample * trajectory_dimensions]` in `1/m`.
    pub traj: Vec<f32>,
    /// Multi-coil complex k-space `[channel * number_of_samples]` (`[re, im]`, `f32`).
    pub data: Vec<[f32; 2]>,
}

impl IsmrmrdAcquisition {
    /// Encode the official 340-byte little-endian `ISMRMRD_AcquisitionHeader`.
    pub fn encode_header(&self) -> [u8; ACQ_HEADER_BYTES] {
        let mut h = [0u8; ACQ_HEADER_BYTES];
        // version = 1 (u16 at 0..2)
        h[0..2].copy_from_slice(&1u16.to_le_bytes());
        // flags (u64 at 2..10)
        h[2..10].copy_from_slice(&self.flags.to_le_bytes());
        // measurement_uid = 0 (u32 at 10..14)
        // scan_counter (u32 at 14..18)
        h[14..18].copy_from_slice(&self.scan_counter.to_le_bytes());
        // acquisition_time_stamp (18..22), physiology_time_stamp[3] (22..34)
        // number_of_samples (u16 at 34..36)
        h[34..36].copy_from_slice(&self.number_of_samples.to_le_bytes());
        // available_channels (u16 at 36..38), active_channels (u16 at 38..40)
        h[36..38].copy_from_slice(&self.active_channels.to_le_bytes());
        h[38..40].copy_from_slice(&self.active_channels.to_le_bytes());
        // channel_mask[16] (u64*16 at 40..168): mark active channels
        let mut mask0 = 0u64;
        for c in 0..(self.active_channels as usize).min(64) {
            mask0 |= 1u64 << c;
        }
        h[40..48].copy_from_slice(&mask0.to_le_bytes());
        // discard_pre (168..170), discard_post (170..172), center_sample (172..174)
        h[168..170].copy_from_slice(&self.discard_pre.to_le_bytes());
        h[170..172].copy_from_slice(&self.discard_post.to_le_bytes());
        h[172..174].copy_from_slice(&self.center_sample.to_le_bytes());
        // encoding_space_ref (174..176), trajectory_dimensions (176..178)
        h[174..176].copy_from_slice(&self.encoding_space_ref.to_le_bytes());
        h[176..178].copy_from_slice(&self.trajectory_dimensions.to_le_bytes());
        // sample_time_us (f32 at 178..182)
        h[178..182].copy_from_slice(&self.sample_time_us.to_le_bytes());
        // position[3] (182..194), read_dir[3] (194..206), phase_dir[3] (206..218), slice_dir[3] (218..230)
        h[194..198].copy_from_slice(&1.0f32.to_le_bytes());
        h[210..214].copy_from_slice(&1.0f32.to_le_bytes());
        h[226..230].copy_from_slice(&1.0f32.to_le_bytes());
        // EncodingCounters (242..276): two encode steps, average, slice, contrast, phase,
        // repetition, set, segment, user[8]
        let counters = [
            self.kspace_encode_step_1,
            self.kspace_encode_step_2,
            self.average,
            self.slice,
            self.contrast,
            self.phase,
            self.repetition,
            self.set,
            self.segment,
        ];
        for (k, counter) in counters.into_iter().enumerate() {
            h[242 + 2 * k..244 + 2 * k].copy_from_slice(&counter.to_le_bytes());
        }
        // user_int[8] (276..308), user_float[8] (308..340)
        if let Some(t) = self.first_phase_time_s {
            h[276..280].copy_from_slice(&HAS_PHASE_TIME.to_le_bytes());
            h[308..312].copy_from_slice(&t.to_le_bytes());
        }
        h
    }

    /// Decode a 340-byte `ISMRMRD_AcquisitionHeader`, without trajectory and data.
    pub(crate) fn decode_header(header: &[u8; ACQ_HEADER_BYTES]) -> Result<Self, Error> {
        let short = |at: usize| u16::from_le_bytes([header[at], header[at + 1]]);
        let word = |at: usize| <[u8; 4]>::try_from(&header[at..at + 4]).unwrap();
        let version = short(0);
        if version != 1 {
            return Err(Kind::File.error(format!("unsupported ISMRMRD header version {version}")));
        }
        let ours = i32::from_le_bytes(word(276)) == HAS_PHASE_TIME;
        Ok(Self {
            flags: u64::from_le_bytes(header[2..10].try_into().unwrap()),
            scan_counter: u32::from_le_bytes(word(14)),
            number_of_samples: short(34),
            active_channels: short(38),
            discard_pre: short(168),
            discard_post: short(170),
            center_sample: short(172),
            encoding_space_ref: short(174),
            trajectory_dimensions: short(176),
            sample_time_us: f32::from_le_bytes(word(178)),
            kspace_encode_step_1: short(242),
            kspace_encode_step_2: short(244),
            average: short(246),
            slice: short(248),
            contrast: short(250),
            phase: short(252),
            repetition: short(254),
            set: short(256),
            segment: short(258),
            first_phase_time_s: ours.then(|| f32::from_le_bytes(word(308))),
            traj: Vec::new(),
            data: Vec::new(),
        })
    }

    /// Numbers of the trajectory and complex samples that belong to the header.
    pub(crate) fn payload_len(&self) -> (usize, usize) {
        let samples = self.number_of_samples as usize;
        (samples * self.trajectory_dimensions as usize, samples * self.active_channels as usize)
    }

    /// Decode a 340-byte `ISMRMRD_AcquisitionHeader` and its trailing trajectory + data payload.
    pub fn decode(header: &[u8; ACQ_HEADER_BYTES], payload: &[u8]) -> Result<(Self, usize), Error> {
        let mut acq = Self::decode_header(header)?;
        let (n_traj, n_data) = acq.payload_len();
        let traj_bytes = n_traj * 4;
        let data_bytes = n_data * 8;
        let total = traj_bytes + data_bytes;
        if payload.len() < total {
            return Err(Kind::File.error("truncated ISMRMRD acquisition payload"));
        }
        let mut traj = Vec::with_capacity(n_traj);
        for &chunk in payload[..traj_bytes].as_chunks::<4>().0 {
            traj.push(f32::from_le_bytes(chunk));
        }
        let mut data = Vec::with_capacity(n_data);
        for chunk in payload[traj_bytes..total].as_chunks::<8>().0 {
            let re = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let im = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            data.push([re, im]);
        }
        (acq.traj, acq.data) = (traj, data);
        Ok((acq, total))
    }
}

/// Complete ISMRMRD dataset (XML header + list of acquisition readouts).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IsmrmrdDataset {
    pub xml_header: String,
    pub acquisitions: Vec<IsmrmrdAcquisition>,
}

impl IsmrmrdDataset {
    /// Build an ISMRMRD dataset directly from a `vlab::image::simulate_image` result.
    pub fn from_image_result(
        result: &ImageResult,
        phantom: &ImagePhantom,
        field_t: f64,
        sequence_name: &str,
    ) -> Result<Self, Error> {
        let kspace = result
            .kspace
            .as_ref()
            .ok_or_else(|| Kind::Usage.error("ImageResult has no kspace (set include_kspace)"))?;
        let n_samples = kspace.len();
        if n_samples == 0 {
            return Err(Kind::Usage.error("empty k-space in ImageResult"));
        }
        let coils = result.coils;
        let header = IsmrmrdHeader {
            field_t,
            nucleus: "1H".into(),
            matrix_size: phantom.dims,
            fov_mm: phantom.fov_m.map(|v| v * 1e3),
            receiver_channels: coils,
            sequence_name: sequence_name.into(),
        };
        // Partition samples into readout lines of length `nx` (or chunk at `u16::MAX` cap).
        let line_len = phantom.dims[0].clamp(1, u16::MAX as usize);
        let dwell_us = if result.times_s.len() >= 2 {
            ((result.times_s[1] - result.times_s[0]).abs() * 1e6).max(0.1) as f32
        } else {
            10.0
        };
        let mut acquisitions = Vec::new();
        for (line_idx, start) in (0..n_samples).step_by(line_len).enumerate() {
            let end = (start + line_len).min(n_samples);
            let ns = end - start;
            let mut traj = Vec::with_capacity(ns * 3);
            for k in &result.k_per_m[start..end] {
                traj.push(k[0] as f32);
                traj.push(k[1] as f32);
                traj.push(k[2] as f32);
            }
            let mut data = Vec::with_capacity(coils * ns);
            for c in 0..coils {
                for row in &kspace[start..end] {
                    data.push([row[c][0] as f32, row[c][1] as f32]);
                }
            }
            let from_centre = |k: &[f64; 3]| k.iter().map(|v| v * v).sum::<f64>();
            let centre = (0..ns)
                .min_by(|&a, &b| {
                    from_centre(&result.k_per_m[start + a])
                        .total_cmp(&from_centre(&result.k_per_m[start + b]))
                })
                .unwrap_or(0);
            acquisitions.push(IsmrmrdAcquisition {
                scan_counter: (line_idx + 1) as u32,
                center_sample: centre as u16,
                first_phase_time_s: result.phase_times_s.get(start).map(|&t| t as f32),
                number_of_samples: ns as u16,
                active_channels: coils as u16,
                trajectory_dimensions: 3,
                sample_time_us: dwell_us,
                kspace_encode_step_1: (line_idx % phantom.dims[1].max(1)) as u16,
                kspace_encode_step_2: (line_idx / phantom.dims[1].max(1)) as u16,
                traj,
                data,
                ..Default::default()
            });
        }
        Ok(Self { xml_header: header.to_xml(), acquisitions })
    }

    /// Serialize into the official MRD binary stream format (`CONFIG_TEXT`, `ACQUISITION`s, `CLOSE`).
    pub fn to_mrd_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        // 1. XML header message
        out.extend_from_slice(&MSG_CONFIG_TEXT.to_le_bytes());
        let xml_b = self.xml_header.as_bytes();
        out.extend_from_slice(&(xml_b.len() as u32).to_le_bytes());
        out.extend_from_slice(xml_b);
        // 2. Acquisitions
        for acq in &self.acquisitions {
            out.extend_from_slice(&MSG_ACQUISITION.to_le_bytes());
            out.extend_from_slice(&acq.encode_header());
            for &t in &acq.traj {
                out.extend_from_slice(&t.to_le_bytes());
            }
            for &[re, im] in &acq.data {
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&im.to_le_bytes());
            }
        }
        // 3. Close message
        out.extend_from_slice(&MSG_CLOSE.to_le_bytes());
        out
    }

    /// Deserialize an MRD binary stream back into [`IsmrmrdDataset`].
    pub fn from_mrd_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut pos = 0usize;
        let mut xml_header = String::new();
        let mut acquisitions = Vec::new();
        while pos + 2 <= bytes.len() {
            let msg_id = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            pos += 2;
            match msg_id {
                MSG_CONFIG_TEXT => {
                    if pos + 4 > bytes.len() {
                        return Err(Kind::File.error("truncated ISMRMRD XML length"));
                    }
                    let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
                    pos += 4;
                    if pos + len > bytes.len() {
                        return Err(Kind::File.error("truncated ISMRMRD XML body"));
                    }
                    xml_header = std::str::from_utf8(&bytes[pos..pos + len])
                        .map_err(|_| Kind::File.error("non-UTF8 ISMRMRD XML header"))?
                        .to_string();
                    pos += len;
                }
                MSG_ACQUISITION => {
                    if pos + ACQ_HEADER_BYTES > bytes.len() {
                        return Err(Kind::File.error("truncated ISMRMRD acquisition header"));
                    }
                    let hdr: [u8; ACQ_HEADER_BYTES] =
                        bytes[pos..pos + ACQ_HEADER_BYTES].try_into().unwrap();
                    pos += ACQ_HEADER_BYTES;
                    let (acq, used) = IsmrmrdAcquisition::decode(&hdr, &bytes[pos..])?;
                    pos += used;
                    acquisitions.push(acq);
                }
                MSG_CLOSE => break,
                other => {
                    return Err(Kind::File.error(format!("unknown ISMRMRD message id {other}")));
                }
            }
        }
        Ok(Self { xml_header, acquisitions })
    }

    /// Serialize directly into an official HDF5 ISMRMRD `.h5` file (`/dataset/xml` and
    /// `/dataset/data` compound table with 340-byte `head`, `vlen<f32> traj`, `vlen<f32> data`),
    /// readable by `h5py`, `ismrmrd-python`, `KomaMRI.jl`, `MRIReco.jl`, and Gadgetron.
    pub fn to_hdf5_bytes(&self) -> Result<Vec<u8>, Error> {
        crate::ismrmrd_hdf5::to_hdf5_bytes(self)
    }

    /// Parse an HDF5 ISMRMRD `.h5` file directly into an [`IsmrmrdDataset`] (supports both
    /// Superblock v0/v1 symbol tables and v2/v3 object headers, plus contiguous and uncompressed
    /// chunked `/dataset/data`).
    pub fn from_hdf5_bytes(bytes: &[u8]) -> Result<Self, Error> {
        crate::ismrmrd_hdf5::from_hdf5_bytes(bytes)
    }

    /// Write an HDF5 ISMRMRD `.h5` file to disk.
    pub fn write_hdf5(&self, path: &std::path::Path) -> Result<(), Error> {
        let bytes = self.to_hdf5_bytes()?;
        std::fs::write(path, bytes)
            .map_err(|e| Kind::File.error(format!("cannot write {}: {e}", path.display())))
    }

    /// Read an HDF5 ISMRMRD `.h5` file from disk.
    pub fn read_hdf5(path: &std::path::Path) -> Result<Self, Error> {
        let bytes = std::fs::read(path)
            .map_err(|e| Kind::File.error(format!("cannot read {}: {e}", path.display())))?;
        Self::from_hdf5_bytes(&bytes)
    }

    /// Write either HDF5 ISMRMRD (`.h5`/`.hdf5`) or MRD wire stream (`.mrd`/other) by extension.
    pub fn write_auto(&self, path: &std::path::Path) -> Result<(), Error> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let bytes =
            if ext == "h5" || ext == "hdf5" { self.to_hdf5_bytes()? } else { self.to_mrd_bytes() };
        std::fs::write(path, bytes)
            .map_err(|e| Kind::File.error(format!("cannot write {}: {e}", path.display())))
    }

    /// Auto-detect HDF5 signature (`\x89HDF\r\n\x1a\n`) vs MRD wire stream and read from bytes.
    pub fn from_auto_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.starts_with(b"\x89HDF\r\n\x1a\n") {
            Self::from_hdf5_bytes(bytes)
        } else {
            Self::from_mrd_bytes(bytes)
        }
    }

    /// Auto-detect HDF5 vs MRD stream and read from disk.
    pub fn read_auto(path: &std::path::Path) -> Result<Self, Error> {
        let bytes = std::fs::read(path)
            .map_err(|e| Kind::File.error(format!("cannot read {}: {e}", path.display())))?;
        Self::from_auto_bytes(&bytes)
    }

    /// Parse `<encodedSpace>` (and optional `<reconSpace>`) matrix size and FOV from `xml_header`.
    pub fn parse_encoding_space(&self) -> Option<IsmrmrdEncodingSpace> {
        let enc = xml_block(&self.xml_header, "encodedSpace")?;
        let dims = xml_xyz_usize(xml_block(enc, "matrixSize")?)?;
        let fov_mm = xml_xyz_f64(xml_block(enc, "fieldOfView_mm")?)?;
        let voxels = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        if voxels.is_none_or(|n| n == 0 || n > MAX_MATRIX_VOXELS)
            || fov_mm.iter().any(|&v| !v.is_finite() || v <= 0.0)
        {
            return None;
        }
        let (recon_dims, recon_fov_m) = match xml_block(&self.xml_header, "reconSpace") {
            Some(rec) => (
                xml_block(rec, "matrixSize").and_then(xml_xyz_usize),
                xml_block(rec, "fieldOfView_mm")
                    .and_then(xml_xyz_f64)
                    .map(|v| [v[0] * 1e-3, v[1] * 1e-3, v[2] * 1e-3]),
            ),
            None => (None, None),
        };
        Some(IsmrmrdEncodingSpace {
            dims,
            fov_m: [fov_mm[0] * 1e-3, fov_mm[1] * 1e-3, fov_mm[2] * 1e-3],
            recon_dims,
            recon_fov_m,
        })
    }

    /// Number of acquisitions flagged as noise-only measurements (`ACQ_IS_NOISE_MEASUREMENT`).
    pub fn noise_acquisition_count(&self) -> usize {
        self.acquisitions.iter().filter(|a| (a.flags & ACQ_IS_NOISE_MEASUREMENT) != 0).count()
    }

    /// Sample at the centre of k-space along the two phase-encoding axes, from
    /// `<encodingLimits>` or else half the matrix.
    fn encode_centres(&self, dims: [usize; 3]) -> [f64; 2] {
        let limits = xml_block(&self.xml_header, "encodingLimits");
        let given = |tag: &str| {
            let block = xml_block(limits?, tag)?;
            xml_block(block, "center")?.trim().parse::<u16>().ok().map(f64::from)
        };
        [("kspace_encoding_step_1", dims[1]), ("kspace_encoding_step_2", dims[2])]
            .map(|(tag, n)| given(tag).unwrap_or((n / 2) as f64))
    }

    /// The samples of one image, in the order of the file.
    ///
    /// Noise, calibration, navigator and phase-correction readouts are left out, and so are the
    /// samples that `discard_pre` and `discard_post` mark. `select` picks a slice, contrast, set or
    /// repetition; a file that holds several and leaves the choice open is refused, since their
    /// samples would end up on the same positions. Averages and segments belong to one image.
    ///
    /// Without a trajectory the positions follow from `<encodedSpace>`, the encode steps and
    /// `center_sample`. A reversed line is turned around first.
    pub fn to_kspace(&self, select: &LabelFilter) -> Result<IsmrmrdSamples, Error> {
        if select.include_nav || select.include_noise {
            return Err(Kind::Usage.error(
                "navigators and noise readouts of an ISMRMRD file cannot go into the image",
            ));
        }
        let picks = |want: Option<i32>, have: u16| want.is_none_or(|v| v == i32::from(have));
        let mut left_out = 0usize;
        let mut chosen: Vec<(usize, &IsmrmrdAcquisition)> = Vec::new();
        for (i, acq) in self.acquisitions.iter().enumerate() {
            let only_calibration = acq.flags & ACQ_IS_PARALLEL_CALIBRATION != 0
                && acq.flags & ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING == 0;
            if acq.flags & ACQ_IS_NOISE_MEASUREMENT != 0 {
                continue;
            }
            if acq.flags & NOT_FOR_THE_IMAGE != 0 || only_calibration {
                left_out += 1;
            } else if picks(select.slc, acq.slice)
                && picks(select.eco, acq.contrast)
                && picks(select.set, acq.set)
                && picks(select.rep, acq.repetition)
            {
                chosen.push((i, acq));
            }
        }
        let Some(&(_, first)) = chosen.first() else {
            return Err(Kind::File.error("the ISMRMRD file holds no readouts for this image"));
        };
        type Counter = fn(&IsmrmrdAcquisition) -> u16;
        let counters: [(&str, &str, Counter); 6] = [
            ("slices", "choose one with --slc", |a| a.slice),
            ("contrasts", "choose one with --eco", |a| a.contrast),
            ("sets", "choose one with --set", |a| a.set),
            ("repetitions", "choose one with --rep", |a| a.repetition),
            ("cardiac phases", "vlab reads one", |a| a.phase),
            ("encoding spaces", "vlab reads one", |a| a.encoding_space_ref),
        ];
        for (name, advice, counter) in counters {
            if chosen.iter().any(|(_, a)| counter(a) != counter(first)) {
                return Err(
                    Kind::Refused.error(format!("the ISMRMRD file holds several {name}; {advice}"))
                );
            }
        }
        if first.encoding_space_ref != 0 {
            return Err(Kind::Refused.error("vlab reads only the first encoding of ISMRMRD files"));
        }

        let enc = self.parse_encoding_space();
        let centres = enc.as_ref().map(|e| self.encode_centres(e.dims));
        let mut out = IsmrmrdSamples { left_out, ..Default::default() };
        for (i, acq) in chosen {
            let wrong = |what: &str| Kind::File.error(format!("ISMRMRD acquisition {i}: {what}"));
            let ns = acq.number_of_samples as usize;
            let nc = acq.active_channels as usize;
            let td = acq.trajectory_dimensions as usize;
            if acq.active_channels != first.active_channels {
                return Err(wrong("number of channels differs from the first readout"));
            }
            if (acq.traj.len(), acq.data.len()) != acq.payload_len() {
                return Err(wrong("samples or trajectory do not match the header"));
            }
            let (pre, post) = (acq.discard_pre as usize, acq.discard_post as usize);
            if pre + post >= ns {
                return Err(wrong("no samples left after discard_pre and discard_post"));
            }
            let dwell_s = f64::from(acq.sample_time_us) * 1e-6;
            if !(dwell_s.is_finite() && dwell_s >= 0.0) {
                return Err(wrong("sample_time_us must be finite and not negative"));
            }
            let centre = acq.center_sample as usize;
            let reversed = acq.flags & ACQ_IS_REVERSE != 0;
            let place = |s: usize| if reversed { ns - 1 - s } else { s } as f64;
            if td == 0 && ns > 1 && (centre == 0 || centre >= ns) {
                return Err(wrong(
                    "center_sample does not point into the line, so its positions are unknown",
                ));
            }
            // B0 turns the image as a whole by the time of the centre, which no magnitude shows.
            let first_s = acq.first_phase_time_s.map(f64::from).filter(|t| t.is_finite());
            out.times_known &= first_s.is_some();
            let first_s = first_s.unwrap_or(-dwell_s * place(centre.min(ns - 1)));
            for s in pre..ns - post {
                let k = match (td, &enc, centres) {
                    (3.., _, _) => [0, 1, 2].map(|a| f64::from(acq.traj[s * td + a])),
                    (2, _, _) => [f64::from(acq.traj[2 * s]), f64::from(acq.traj[2 * s + 1]), 0.0],
                    (0, Some(e), Some(mid)) => {
                        let at = |a: usize, steps: f64| {
                            if e.dims[a] > 1 { steps / e.fov_m[a] } else { 0.0 }
                        };
                        [
                            at(0, place(s) - centre as f64),
                            at(1, f64::from(acq.kspace_encode_step_1) - mid[0]),
                            at(2, f64::from(acq.kspace_encode_step_2) - mid[1]),
                        ]
                    }
                    (0, _, _) => {
                        return Err(wrong("no trajectory, and the header has no <encodedSpace>"));
                    }
                    _ => return Err(wrong("a trajectory of one dimension is not supported")),
                };
                out.k_per_m.push(k);
                out.times_s.push(first_s + s as f64 * dwell_s);
                out.kspace.push((0..nc).map(|c| acq.data[c * ns + s].map(f64::from)).collect());
            }
        }
        Ok(out)
    }
}

/// Samples of one image from an ISMRMRD file.
#[derive(Clone, Debug)]
pub struct IsmrmrdSamples {
    pub k_per_m: Vec<[f64; 3]>,
    /// `[sample][coil]`.
    pub kspace: Vec<Vec<[f64; 2]>>,
    /// Time over which B0 has turned each sample. Files of `vlab` hold it. For others every readout
    /// counts from its own centre, which is right for one readout per excitation.
    pub times_s: Vec<f64>,
    pub times_known: bool,
    /// Readouts for calibration, navigation or phase correction.
    pub left_out: usize,
}

impl Default for IsmrmrdSamples {
    fn default() -> Self {
        Self {
            k_per_m: Vec::new(),
            kspace: Vec::new(),
            times_s: Vec::new(),
            times_known: true,
            left_out: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cartesian_to_kspace_synthesizes_coords_and_skips_noise_acquisitions() {
        let hdr = IsmrmrdHeader {
            field_t: 2.89362,
            nucleus: "1H".into(),
            matrix_size: [4, 2, 1],
            fov_mm: [400.0, 200.0, 5.0],
            receiver_channels: 2,
            sequence_name: "Flash".into(),
        };
        let noise = IsmrmrdAcquisition {
            scan_counter: 1,
            flags: ACQ_IS_NOISE_MEASUREMENT,
            number_of_samples: 4,
            active_channels: 2,
            trajectory_dimensions: 0,
            sample_time_us: 15.0,
            data: vec![[99.0, 99.0]; 8],
            ..Default::default()
        };
        let img_line = IsmrmrdAcquisition {
            scan_counter: 2,
            flags: 0,
            number_of_samples: 4,
            active_channels: 2,
            trajectory_dimensions: 0,
            sample_time_us: 4.9,
            kspace_encode_step_1: 1,
            center_sample: 2,
            data: vec![[1.0, 0.0]; 8],
            ..Default::default()
        };
        let ds = IsmrmrdDataset { xml_header: hdr.to_xml(), acquisitions: vec![noise, img_line] };
        assert_eq!(ds.noise_acquisition_count(), 1);
        let enc = ds.parse_encoding_space().expect("encoding space");
        assert_eq!(enc.dims, [4, 2, 1]);
        assert!((enc.fov_m[0] - 0.4).abs() < 1e-12 && (enc.fov_m[1] - 0.2).abs() < 1e-12);
        let IsmrmrdSamples { k_per_m, kspace, .. } = ds.to_kspace(&LabelFilter::default()).unwrap();
        assert_eq!(k_per_m.len(), 4);
        assert_eq!(kspace.len(), 4);
        // kx = (s - 2) / 0.4 = [-5, -2.5, 0, +2.5]; ky = (1 - 1) / 0.2 = 0
        assert!((k_per_m[0][0] - (-5.0)).abs() < 1e-12);
        assert!((k_per_m[2][0] - 0.0).abs() < 1e-12);
        assert!((k_per_m[3][0] - 2.5).abs() < 1e-12);
        assert!(k_per_m.iter().all(|k| k[1].abs() < 1e-12 && k[2].abs() < 1e-12));
        // Noise acquisition (99.0) must not leak into imaging k-space
        assert!((kspace[0][0][0] - 1.0).abs() < 1e-12);
    }

    /// A dataset of 4 x 2 with `fov` 0.4 by 0.2 m and one coil.
    fn lines(acquisitions: Vec<IsmrmrdAcquisition>) -> IsmrmrdDataset {
        let header = IsmrmrdHeader {
            field_t: 7.0,
            nucleus: "1H".into(),
            matrix_size: [4, 2, 1],
            fov_mm: [400.0, 200.0, 5.0],
            receiver_channels: 1,
            sequence_name: "test".into(),
        };
        IsmrmrdDataset { xml_header: header.to_xml(), acquisitions }
    }

    fn line(change: impl Fn(&mut IsmrmrdAcquisition)) -> IsmrmrdAcquisition {
        let mut acq = IsmrmrdAcquisition {
            number_of_samples: 4,
            active_channels: 1,
            sample_time_us: 10.0,
            center_sample: 2,
            data: (0..4).map(|s| [s as f32, 0.0]).collect(),
            ..Default::default()
        };
        change(&mut acq);
        acq
    }

    /// The four samples of a line lie 2.5 per metre apart. Every line used to count from its own
    /// middle, forwards, with all its samples.
    #[test]
    fn position_follows_the_centre_the_direction_and_the_discarded_samples() {
        let kx = |acq: IsmrmrdAcquisition| {
            // Through the file, so that the header holds the fields too.
            for bytes in [lines(vec![acq.clone()]).to_mrd_bytes(), {
                lines(vec![acq.clone()]).to_hdf5_bytes().unwrap()
            }] {
                let back = IsmrmrdDataset::from_auto_bytes(&bytes).unwrap();
                let direct = lines(vec![acq.clone()]).to_kspace(&LabelFilter::default()).unwrap();
                let read = back.to_kspace(&LabelFilter::default()).unwrap();
                assert_eq!(direct.k_per_m, read.k_per_m);
                assert_eq!(direct.times_s, read.times_s);
            }
            let out = lines(vec![acq]).to_kspace(&LabelFilter::default()).unwrap();
            let k: Vec<f64> = out.k_per_m.iter().map(|k| k[0] / 2.5).collect();
            let v: Vec<f64> = out.kspace.iter().map(|row| row[0][0]).collect();
            (k, v)
        };
        assert_eq!(kx(line(|_| ())), (vec![-2.0, -1.0, 0.0, 1.0], vec![0.0, 1.0, 2.0, 3.0]));
        // A partial echo.
        assert_eq!(kx(line(|a| a.center_sample = 1)).0, [-1.0, 0.0, 1.0, 2.0]);
        // The same positions from the other side.
        assert_eq!(kx(line(|a| a.flags = ACQ_IS_REVERSE)).0, [1.0, 0.0, -1.0, -2.0]);
        let (k, v) = kx(line(|a| (a.discard_pre, a.discard_post) = (1, 1)));
        assert_eq!((k, v), (vec![-1.0, 0.0], vec![1.0, 2.0]));
        for wrong in [0, 4] {
            let ds = lines(vec![line(|a| a.center_sample = wrong)]);
            assert!(ds.to_kspace(&LabelFilter::default()).is_err(), "centre {wrong}");
        }
        // The centre of the phase encoding comes from the header.
        let mut ds = lines(vec![line(|a| a.kspace_encode_step_1 = 1)]);
        assert_eq!(ds.to_kspace(&LabelFilter::default()).unwrap().k_per_m[0][1], 0.0);
        ds.xml_header = ds.xml_header.replace(
            "<trajectory>",
            "<encodingLimits><kspace_encoding_step_1><minimum>0</minimum><maximum>1</maximum>\
             <center>0</center></kspace_encoding_step_1></encodingLimits><trajectory>",
        );
        let k = ds.to_kspace(&LabelFilter::default()).unwrap().k_per_m;
        assert!((k[0][1] - 5.0).abs() < 1e-12);
    }

    /// Two slices used to be averaged into one image, and a navigator went along.
    #[test]
    fn one_image_holds_one_slice_and_no_navigators() {
        let ds = lines(vec![
            line(|a| a.flags = ACQ_IS_NAVIGATION_DATA),
            line(|a| a.flags = ACQ_IS_PHASECORR_DATA | ACQ_IS_REVERSE),
            line(|a| a.flags = ACQ_IS_PARALLEL_CALIBRATION),
            line(|a| {
                a.flags = ACQ_IS_PARALLEL_CALIBRATION | ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING
            }),
            line(|a| {
                a.slice = 1;
                a.data = vec![[7.0, 0.0]; 4];
            }),
        ]);
        let refused = ds.to_kspace(&LabelFilter::default()).unwrap_err();
        assert!(refused.to_string().contains("--slc"), "{refused}");
        let one = |slc| ds.to_kspace(&LabelFilter { slc: Some(slc), ..Default::default() });
        let second = one(1).unwrap();
        assert_eq!((second.kspace.len(), second.kspace[0][0][0], second.left_out), (4, 7.0, 3));
        assert_eq!(one(0).unwrap().kspace.len(), 4);
        assert!(one(2).is_err());
        type Change = fn(&mut IsmrmrdAcquisition);
        let changes: [Change; 5] = [
            |a| a.contrast = 1,
            |a| a.set = 1,
            |a| a.repetition = 1,
            |a| a.phase = 1,
            |a| a.encoding_space_ref = 1,
        ];
        for change in changes {
            let ds = lines(vec![line(|_| ()), line(change)]);
            assert!(ds.to_kspace(&LabelFilter::default()).is_err());
        }
        let averages = lines(vec![line(|_| ()), line(|a| (a.average, a.segment) = (1, 1))]);
        assert_eq!(averages.to_kspace(&LabelFilter::default()).unwrap().kspace.len(), 8);
    }

    /// The clock used to run on over all readouts, 40 us per line here, without the time between.
    #[test]
    fn every_readout_has_its_own_time() {
        let times = |ds: IsmrmrdDataset| {
            let out = ds.to_kspace(&LabelFilter::default()).unwrap();
            (out.times_s.iter().map(|t| (t * 1e6).round()).collect::<Vec<_>>(), out.times_known)
        };
        let two = lines(vec![line(|_| ()), line(|a| a.kspace_encode_step_1 = 1)]);
        let own = [-20.0, -10.0, 0.0, 10.0];
        assert_eq!(times(two), ([own, own].concat(), false));
        let ours = lines(vec![line(|a| a.first_phase_time_s = Some(3e-3))]);
        let ours = IsmrmrdDataset::from_auto_bytes(&ours.to_hdf5_bytes().unwrap()).unwrap();
        assert_eq!(times(ours), (vec![3000.0, 3010.0, 3020.0, 3030.0], true));
    }
}
