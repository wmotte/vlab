//! CLI subcommand `vlab seq-gen` for generating signed Pulseq 1.5.0 template sequences.

use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    error::{Error, Kind},
    seq::generate::{TemplateKind, TemplateParams, generate_template},
};

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum SeqKindArg {
    Gre,
    Se,
    Tse,
    Bssfp,
    Epi,
    Mp2rage,
    Flair,
    Cest,
    Press,
}

impl SeqKindArg {
    fn into_kind(self) -> TemplateKind {
        match self {
            Self::Gre => TemplateKind::Gre,
            Self::Se => TemplateKind::Se,
            Self::Tse => TemplateKind::Tse,
            Self::Bssfp => TemplateKind::Bssfp,
            Self::Epi => TemplateKind::Epi,
            Self::Mp2rage => TemplateKind::Mp2rage,
            Self::Flair => TemplateKind::Flair,
            Self::Cest => TemplateKind::Cest,
            Self::Press => TemplateKind::Press,
        }
    }
}

#[derive(Args)]
pub(crate) struct SeqGenArgs {
    /// Template kind (`gre`, `se`, `tse`, `bssfp`, `epi`, `mp2rage`, `flair`, `cest`, `press`).
    #[arg(long, value_enum)]
    pub(crate) kind: SeqKindArg,
    /// Output `.seq` file path (omit to return the sequence text in JSON).
    #[arg(long)]
    pub(crate) out: Option<PathBuf>,
    /// Repetition time in ms, by default 20, 100 for `tse`, 5000 for `mp2rage` and `flair` (not for `epi`, `cest`, `press`).
    #[arg(long)]
    pub(crate) tr_ms: Option<f64>,
    /// Echo time in ms, by default 5 (not for `epi`, `mp2rage`, `cest`). A time that does not fit
    /// is refused.
    #[arg(long)]
    pub(crate) te_ms: Option<f64>,
    /// Inversion time in ms, by default 900 (for `mp2rage`, whose second is twice as long, and `flair`).
    #[arg(long)]
    pub(crate) ti_ms: Option<f64>,
    /// Excitation flip angle in degrees, by default 15 (for `gre`, `bssfp`, `epi`) or 10, which is
    /// also the largest (for `mp2rage`).
    #[arg(long)]
    pub(crate) flip_deg: Option<f64>,
    /// Matrix size (phase/readout points).
    #[arg(long, default_value_t = 16)]
    pub(crate) matrix: usize,
    /// Field of view in mm.
    #[arg(long, default_value_t = 192.0)]
    pub(crate) fov_mm: f64,
    /// Echo train length, by default 4 (for `tse`).
    #[arg(long)]
    pub(crate) echo_train: Option<usize>,
    /// Disable quadratic RF spoiling (for `gre`).
    #[arg(long)]
    pub(crate) no_rf_spoiling: bool,
    /// Main field strength in tesla, by default 7 (used for ppm offsets in `cest`).
    #[arg(long)]
    pub(crate) field: Option<f64>,
}

impl SeqGenArgs {
    /// Refuses what the chosen template would leave unused or change without a word.
    fn refuse_unused(&self) -> Result<(), Error> {
        use SeqKindArg::*;
        let kind = self.kind;
        let name = kind.to_possible_value().expect("no kind is skipped");
        for (option, given, used) in [
            ("--tr-ms", self.tr_ms.is_some(), !matches!(kind, Epi | Cest | Press)),
            ("--te-ms", self.te_ms.is_some(), !matches!(kind, Epi | Mp2rage | Cest)),
            ("--ti-ms", self.ti_ms.is_some(), matches!(kind, Mp2rage | Flair)),
            ("--flip-deg", self.flip_deg.is_some(), matches!(kind, Gre | Bssfp | Epi | Mp2rage)),
            ("--echo-train", self.echo_train.is_some(), matches!(kind, Tse)),
            ("--no-rf-spoiling", self.no_rf_spoiling, matches!(kind, Gre)),
            ("--field", self.field.is_some(), matches!(kind, Cest)),
        ] {
            if given && !used {
                let name = name.get_name();
                return Err(Kind::Usage.error(format!("{option} has no effect on --kind {name}")));
            }
        }
        if matches!(kind, Mp2rage) && self.flip_deg.is_some_and(|flip| flip > 10.0) {
            return Err(Kind::Usage.error("--flip-deg is at most 10 for --kind mp2rage"));
        }
        if self.echo_train.is_some_and(|n| n == 0 || n > self.matrix) {
            return Err(Kind::Usage.error("--echo-train must lie between 1 and --matrix"));
        }
        Ok(())
    }
}

pub(crate) fn run(a: &SeqGenArgs) -> Result<Value, Error> {
    a.refuse_unused()?;
    let field = a.field.unwrap_or(7.0);
    let usual = TemplateParams::for_kind(a.kind.into_kind());
    let params = TemplateParams {
        kind: usual.kind,
        tr_ms: a.tr_ms.unwrap_or(usual.tr_ms),
        te_ms: a.te_ms.unwrap_or(usual.te_ms),
        ti_ms: a.ti_ms.unwrap_or(usual.ti_ms),
        flip_deg: a.flip_deg.unwrap_or(usual.flip_deg),
        matrix: a.matrix,
        fov_mm: a.fov_mm,
        echo_train: a.echo_train.unwrap_or(usual.echo_train),
        rf_spoiling: !a.no_rf_spoiling,
        field_t: field,
    };
    let seq_text = generate_template(&params)?;
    let parsed = vlab::seq::parse(&seq_text, field)?;
    if let Some(path) = &a.out {
        std::fs::write(path, &seq_text)
            .map_err(|e| Kind::File.error(format!("failed to write {}: {e}", path.display())))?;
    }
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "out": a.out,
        "blocks": parsed.blocks.len(),
        "duration_ms": parsed.duration() * 1e3,
        "signed": parsed.signed,
        "seq": if a.out.is_none() { Value::String(seq_text) } else { Value::Null },
    }))
}
