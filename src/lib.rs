//! Virtual MR laboratory: pulse, safety, and signal calculations.
//!
//! Units are SI unless a name says otherwise: seconds, tesla, hertz, radians.
//!
//! Module layout by architectural layer (split across workspace crates for parallel compilation):
//! - **Primitives (`vlab-primitives`):** [`bloch`], [`mt`], [`linalg`], [`pulse`], [`tissue`], [`error`]
//! - **Pulseq files (`vlab-pulseq`):** [`seq`]; **GPU (`vlab-metal`):** [`metal`]
//! - **Scanner and body (`vlab-hardware`, `vlab-em`):** [`hardware`]; **limits (`vlab-safety`):** [`safety`]
//! - `vlab-core` gives all of these one name and holds no code of its own
//! - **Solvers & optimisation:** [`signal`], [`pdg`], [`trajectory`], [`reduced`], [`compartment`],
//!   [`cest`], [`mre`], [`mrs`], [`microstructure`], [`image`], [`autodiff`]
//! - **Diagnostics:** [`acquisition`], [`line`], [`measure`], [`summary`]
//! - **Native C-ABI shared library:** built separately in `crates/vlab-cdylib` (`libvlab`)

pub use vlab_core::{
    GAMMA, GAMMA_HZ_PER_T, Nucleus, bloch, complex, error, fft, hardware, linalg, metal, mt, pulse,
    safety, seq, tissue,
};
pub use vlab_solvers::{
    acquisition, confidence, flow, line, measure, pdg, reduced, sensitivity, signal, summary,
    trajectory,
};

#[doc(hidden)]
pub use vlab_core::lanes;

pub use vlab_autodiff as autodiff;
pub use vlab_cest as cest;
pub use vlab_compartment as compartment;
pub use vlab_image as image;
pub use vlab_microstructure as microstructure;
pub use vlab_mre as mre;
pub use vlab_mrs as mrs;
