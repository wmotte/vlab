//! Foundations of `vlab`: Bloch and MT steps, pulses, tissue, errors and small mathematics.
//!
//! Units are SI unless a name says otherwise: seconds, tesla, hertz, radians.

#![forbid(unsafe_code)]

/// Proton gyromagnetic ratio divided by 2 pi, in Hz/T.
pub const GAMMA_HZ_PER_T: f64 = 42.577_478e6;
/// Proton gyromagnetic ratio in rad/s/T.
pub const GAMMA: f64 = GAMMA_HZ_PER_T * 2.0 * std::f64::consts::PI;

/// NMR-active nucleus specifying the gyromagnetic ratio `gamma / (2 pi)` in Hz/T
/// (CODATA / IUPAC reference values).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "nucleus", content = "gamma_hz_per_t", rename_all = "lowercase")]
pub enum Nucleus {
    /// Hydrogen-1 (proton): `42.577478 MHz/T`.
    #[default]
    H1,
    /// Fluorine-19: `40.077570 MHz/T`.
    F19,
    /// Phosphorus-31: `17.251440 MHz/T`.
    P31,
    /// Sodium-23: `11.268832 MHz/T`.
    Na23,
    /// Carbon-13: `10.708400 MHz/T`.
    C13,
    /// Arbitrary positive gyromagnetic ratio `gamma / (2 pi)` in Hz/T.
    Custom(f64),
}

impl Nucleus {
    /// Parse standard nucleus names (`h1`/`1h`, `na23`/`23na`, `p31`/`31p`, `c13`/`13c`, `f19`/`19f`).
    pub fn from_name(name: &str) -> Result<Self, error::Error> {
        match name.trim().to_ascii_lowercase().as_str() {
            "h1" | "1h" | "proton" => Ok(Self::H1),
            "f19" | "19f" => Ok(Self::F19),
            "p31" | "31p" => Ok(Self::P31),
            "na23" | "23na" | "sodium" => Ok(Self::Na23),
            "c13" | "13c" => Ok(Self::C13),
            other => Err(error::Kind::Usage
                .error(format!("unknown nucleus '{other}' (expected h1, f19, p31, na23, or c13)"))),
        }
    }

    /// The nucleus of an optional name in a model file; without a name it is `1H`.
    pub fn from_optional_name(name: Option<&str>) -> Result<Self, error::Error> {
        name.map_or(Ok(Self::H1), Self::from_name)
    }

    /// Gyromagnetic ratio `gamma / (2 pi)` in Hz/T.
    pub fn gamma_hz_per_t(self) -> Result<f64, error::Error> {
        let g = match self {
            Self::H1 => GAMMA_HZ_PER_T,
            Self::F19 => 40.077_570e6,
            Self::P31 => 17.251_440e6,
            Self::Na23 => 11.268_832e6,
            Self::C13 => 10.708_400e6,
            Self::Custom(v) => v,
        };
        if !g.is_finite() || g <= 0.0 {
            return Err(error::Kind::Usage.error("nucleus gamma_hz_per_t must be finite and > 0"));
        }
        Ok(g)
    }

    /// Gyromagnetic ratio `gamma` in rad/(s*T).
    pub fn gamma_rad_per_s_t(self) -> Result<f64, error::Error> {
        Ok(self.gamma_hz_per_t()? * std::f64::consts::TAU)
    }

    /// Ratio `gamma_X / gamma_1H` (1.0 for protons).
    pub fn relative_to_h1(self) -> Result<f64, error::Error> {
        Ok(self.gamma_hz_per_t()? / GAMMA_HZ_PER_T)
    }

    /// Canonical lowercase label for reports and diagnostics.
    pub fn label(self) -> String {
        match self {
            Self::H1 => "h1".into(),
            Self::F19 => "f19".into(),
            Self::P31 => "p31".into(),
            Self::Na23 => "na23".into(),
            Self::C13 => "c13".into(),
            Self::Custom(g) => format!("custom({g:.3} Hz/T)"),
        }
    }
}

pub mod bloch;
pub mod complex;
pub mod error;
pub mod fft;
#[doc(hidden)]
pub mod lanes;
pub mod linalg;
pub mod mt;
pub mod pulse;
pub mod tissue;
pub mod window;
