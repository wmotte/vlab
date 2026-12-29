//! What the designer edits: parameters, blocks and loops.

use super::expr::Expr;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Project {
    /// Version of this file format.
    pub format: u32,
    #[serde(default)]
    pub name: String,
    /// Main field in tesla.
    pub field_t: f64,
    /// Field of view in mm and matrix size, for the file and the phantom.
    pub fov_mm: [Expr; 3],
    pub matrix: [Expr; 2],
    /// Evaluated in this order; a later one may use an earlier one.
    #[serde(default)]
    pub params: Vec<Param>,
    pub items: Vec<Node>,
    #[serde(default)]
    pub raster: Raster,
    /// Other definitions, copied into the file as they are.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub definitions: BTreeMap<String, String>,
    /// Waveforms of an imported file, by their number.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shapes: BTreeMap<usize, Shape>,
    /// Extension sections of an imported file, word for word.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub extensions: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Param {
    pub name: String,
    pub value: Expr,
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub note: String,
}

/// Raster times in seconds.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Raster {
    pub rf: f64,
    pub gradient: f64,
    pub block: f64,
    pub adc: f64,
}

impl Default for Raster {
    fn default() -> Self {
        Self { rf: 1e-6, gradient: 1e-5, block: 1e-5, adc: 1e-7 }
    }
}

/// A shape as the file stores it, compressed or not.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    pub samples: usize,
    pub data: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Node {
    Block(Box<Block>),
    Loop(Loop),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Loop {
    #[serde(default)]
    pub id: u32,
    #[serde(default)]
    pub name: String,
    /// Counts from 0 to `count - 1` in the formulas inside.
    pub var: String,
    pub count: Expr,
    pub items: Vec<Node>,
}

/// Everything in a block starts together. It lasts until its last event ends, or longer if
/// `duration` (ms) says so.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Block {
    #[serde(default)]
    pub id: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<Expr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rf: Option<Rf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gx: Option<Gradient>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gy: Option<Gradient>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gz: Option<Gradient>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adc: Option<Adc>,
    /// Number in the extension list of an imported file.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub ext: usize,
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}

fn one() -> Expr {
    1.0.into()
}
fn sinc_lobes() -> Expr {
    4.0.into()
}
fn hamming() -> Expr {
    0.46.into()
}

/// Times in µs and angles in degrees, except the total duration in ms.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum Rf {
    Block(Pulse),
    Sinc {
        #[serde(flatten)]
        pulse: Pulse,
        /// Time-bandwidth product.
        #[serde(default = "sinc_lobes")]
        tbw: Expr,
        /// Weight of the cosine in the window: 0 for none, 0.46 for Hamming, 0.5 for Hann.
        #[serde(default = "hamming")]
        window: Expr,
    },
    Gauss {
        #[serde(flatten)]
        pulse: Pulse,
        #[serde(default = "sinc_lobes")]
        tbw: Expr,
    },
    /// Hyperbolic secant for adiabatic inversion: `sech(beta x)^(1 + i mu)` for x from -1 to 1.
    Sech {
        #[serde(flatten)]
        pulse: Pulse,
        beta: Expr,
        mu: Expr,
    },
    /// Amplitude and phase (degrees) as formulas of `x`, from -1 to 1 over the pulse.
    Formula {
        #[serde(flatten)]
        pulse: Pulse,
        amplitude: Expr,
        phase_curve: Expr,
    },
    /// An event of an imported file, in the units of that file.
    Imported(ImportedRf),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Pulse {
    /// Flip angle on resonance. Ignored if `b1_ut` gives the peak amplitude.
    #[serde(default)]
    pub flip: Expr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b1_ut: Option<Expr>,
    /// Milliseconds.
    pub duration: Expr,
    #[serde(default)]
    pub delay: Expr,
    #[serde(default)]
    pub phase: Expr,
    /// Hertz.
    #[serde(default)]
    pub freq: Expr,
    /// The letter of Pulseq: e, r, i, s, p, o or u.
    #[serde(rename = "use")]
    pub use_: String,
    /// The pulse is left out where this is 0; the block keeps its length.
    #[serde(default = "one")]
    pub when: Expr,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedRf {
    pub amplitude_hz: Expr,
    pub magnitude: usize,
    pub phase_shape: usize,
    pub time: i64,
    pub center_us: f64,
    pub delay_us: f64,
    pub freq_ppm: f64,
    pub phase_ppm: f64,
    pub freq_hz: Expr,
    pub phase_rad: Expr,
    #[serde(rename = "use")]
    pub use_: String,
}

/// Times in µs.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum Gradient {
    Trapezoid {
        #[serde(flatten)]
        size: Size,
        rise: Expr,
        flat: Expr,
        fall: Expr,
        #[serde(default)]
        delay: Expr,
        #[serde(default = "one")]
        when: Expr,
    },
    /// Amplitude (mT/m) as a formula of the time `t` in ms since its start.
    Formula {
        amplitude: Expr,
        /// Milliseconds.
        duration: Expr,
        #[serde(default)]
        delay: Expr,
        #[serde(default = "one")]
        when: Expr,
    },
    /// An event of an imported file, in the units of that file.
    Imported {
        amplitude_hz_per_m: Expr,
        first_hz_per_m: f64,
        last_hz_per_m: f64,
        waveform: usize,
        time: i64,
        delay_us: f64,
    },
}

/// One of three ways to say how strong a trapezoid is.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Size {
    /// mT/m
    Amplitude(Expr),
    /// Whole area in cycles per metre.
    Area(Expr),
    /// Area of the plateau in cycles per metre.
    FlatArea(Expr),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adc {
    pub samples: Expr,
    /// µs
    pub dwell: Expr,
    #[serde(default)]
    pub delay: Expr,
    #[serde(default)]
    pub phase: Expr,
    #[serde(default)]
    pub freq: Expr,
    #[serde(default = "one")]
    pub when: Expr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imported: Option<ImportedAdc>,
}

/// Parts of an imported readout that the editor shows but does not change.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedAdc {
    pub freq_ppm: f64,
    pub phase_ppm: f64,
    pub phase_shape: usize,
}
