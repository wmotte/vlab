//! Limits that the models of the scanner and the design screening share. `vlab-safety` holds the
//! others, and the version that has to change with any of them.

/// (window in s, limit of the head SAR in W/kg).
pub const SAR_WINDOWS: [(f64, f64); 2] = [(10.0, 4.0), (360.0, 2.0)];
/// Gradient amplitude in T/m.
pub const MAX_GRADIENT: f64 = 40e-3;
/// Slew rate in T/m/s.
pub const MAX_SLEW: f64 = 200.0;
/// IEC 60601-2-33 normal-mode local 10 g SAR limit in the head (W/kg, 6 min).
pub const IEC_LOCAL_10G_LIMIT: f64 = 10.0;

/// Pulseq rounds amplitudes to six digits; a value within this fraction counts as equal.
pub const ROUNDING: f64 = 1e-5;
/// Gradient jump threshold in T/m (`MAX_GRADIENT * ROUNDING`), shared across safety and PNS.
pub const JUMP_T_PER_M: f64 = MAX_GRADIENT * ROUNDING;
