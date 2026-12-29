use super::{
    Coil, ConcomitantRef, Margin, ROUNDING, Report, Scanner, Verdict, check_joint_with, check_with,
    local, nerves,
};
use crate::{
    error::Error,
    hardware::{
        concomitant::Concomitant,
        pns::PnsModel,
        vop::{BlockDrive, VopModel},
    },
    seq::Sequence,
};

/// Extended virtual hardware screening: composes base/joint checks with optional PNS,
/// multi-channel VOP SAR (head + 10g local), and concomitant-field diagnostics.
///
/// Never relaxes an existing rejection. For pTx sequences, VOP screening replaces
/// the single-channel SAR / channel-count `NotAssessed` status only when the VOP model
/// is valid, Hermitian PSD, and matches the transmit channel count.
pub fn check_hardware(
    seq: &Sequence,
    coil: &Coil,
    joint: bool,
    pns: Option<&PnsModel>,
    ptx: Option<(&VopModel, &[BlockDrive], Option<f64>)>,
    concomitant: Option<Concomitant>,
) -> Result<Report, Error> {
    let scanner = Scanner { field_t: concomitant.map(|c| c.b0_t), ..Scanner::default() };
    let report = if joint {
        check_joint_with(seq, coil, &scanner)?
    } else {
        check_with(seq, coil, &scanner)?
    };
    extend(report, seq, coil, pns, ptx, concomitant)
}

/// The additions of `check_hardware` on a report that exists already.
pub fn extend(
    report: Report,
    seq: &Sequence,
    coil: &Coil,
    pns: Option<&PnsModel>,
    ptx: Option<(&VopModel, &[BlockDrive], Option<f64>)>,
    concomitant: Option<Concomitant>,
) -> Result<Report, Error> {
    extend_with_ref(
        report,
        seq,
        coil,
        pns,
        ptx,
        concomitant.map(|c| (c, ConcomitantRef::default())),
    )
}

/// Like `extend`, with an explicit reference radius and voxel size for concomitant diagnostics.
pub fn extend_with_ref(
    mut report: Report,
    seq: &Sequence,
    coil: &Coil,
    pns: Option<&PnsModel>,
    ptx: Option<(&VopModel, &[BlockDrive], Option<f64>)>,
    concomitant: Option<(Concomitant, ConcomitantRef)>,
) -> Result<Report, Error> {
    if let Some((vop_model, drives, v_per_hz)) = ptx {
        let ptx_report =
            vop_model.evaluate_cycle_for_nucleus(seq.duration(), drives, v_per_hz, seq.nucleus)?;
        // When a validated VOP model assesses a pTx sequence, replace single-channel-only
        // `NotAssessed` reasons about transmit channels / scalar SAR factor (while keeping
        // every rejection and every other unknown reason intact!).
        if let Some(ch) = coil.transmit_channels
            && ch as usize != vop_model.channels
        {
            report.unknown(format!(
                "number of transmit channels of the coil ({ch}) does not match the VOP model ({})",
                vop_model.channels
            ));
        } else {
            let replaced = [
                "more than one transmit channel with its own drive",
                "no scale factor from B1+ to SAR given",
                "number of transmit channels not given",
            ];
            let was_not_assessed = report.verdict == Verdict::NotAssessed;
            report.reasons.retain(|r| !replaced.iter().any(|p| r == p));
            if was_not_assessed && report.reasons.is_empty() {
                report.verdict = Verdict::NotRejected;
            }
        }
        if let Ok(vnuc) = vop_model.target_nucleus()
            && vnuc != seq.nucleus
        {
            report.unknown(format!(
                "VOP model is calibrated for {}, but the check runs for {}",
                vnuc.label(),
                seq.nucleus.label()
            ));
        }
        if let (Some(vf), Some(sf)) = (vop_model.field_t, report.field_t)
            && vf.is_finite()
            && sf.is_finite()
            && (vf - sf).abs() > 0.5
        {
            report.unknown(format!("VOP model is for {vf:.1} T, but the check runs at {sf:.1} T"));
        }
        if let (Some(vf), Some(cf)) = (vop_model.field_t, coil.field_t)
            && vf.is_finite()
            && cf.is_finite()
            && (vf - cf).abs() > 0.5
        {
            report
                .unknown(format!("VOP model is for {vf:.1} T, but the coil file is for {cf:.1} T"));
        }
        if let Some(limit_v) = ptx_report.max_channel_volts {
            report.margins.push(Margin {
                limit: "ptx_channel_volts",
                ratio: Some(ptx_report.peak_channel_volts / limit_v),
            });
        }
        report.margins.extend([
            Margin { limit: "ptx_sar_head_10s", ratio: Some(ptx_report.head_windows[0].ratio) },
            Margin { limit: "ptx_sar_head_360s", ratio: Some(ptx_report.head_windows[1].ratio) },
            Margin {
                limit: "ptx_sar_local_10g_10s",
                ratio: Some(ptx_report.local_10g_windows[0].ratio),
            },
            Margin {
                limit: "ptx_sar_local_10g_360s",
                ratio: Some(ptx_report.local_10g_windows[1].ratio),
            },
        ]);
        for reason in &ptx_report.reasons {
            report.reject(reason.clone());
        }
        if vop_model.evidence == Some(local::Evidence::Synthetic) {
            report.unknown("the VOP model is synthetic and says nothing about a real coil".into());
        } else if vop_model.evidence == Some(local::Evidence::UniformSphere) {
            report.unknown(
                "the VOP model uses a uniform sphere without heterogeneous anatomical hot spots"
                    .into(),
            );
        }
        let several = seq.parallel_transmit
            || vop_model.channels > 1
            || coil.transmit_channels.is_some_and(|n| n != 1);
        // A field model gives its own bound of the peak.
        if several && report.local_sar.is_none() {
            report.ptx_peak(coil, ptx_report.b1_peak_bound_ut);
        }
        report.ptx_sar = Some(ptx_report);
    }

    if let Some(model) = pns {
        let human = 100.0 * nerves::MAX_STIMULATION;
        let clamped_model;
        let effective = if !coil.preclinical && model.limit_percent > human * (1.0 + ROUNDING) {
            report.unknown(format!(
                "PNS limit {} % exceeds the human limit of {human:.0} %",
                model.limit_percent
            ));
            clamped_model = PnsModel { limit_percent: human, ..model.clone() };
            &clamped_model
        } else {
            model
        };
        let pns_report = effective.evaluate(seq)?;
        let ratio = (!pns_report.ratio.is_nan()).then_some(pns_report.ratio);
        report.margins.push(Margin { limit: "pns", ratio });
        if pns_report.exceeded {
            report.reject(format!(
                "nerve stimulation ({}) is {:.1}%, at most {:.1}% allowed",
                pns_report.model, pns_report.peak_percent, pns_report.limit_percent
            ));
        }
        if !pns_report.unknown_axes.is_empty() {
            report.unknown("no threshold for nerve stimulation on an axis in use".into());
        }
        report.pns = Some(pns_report);
    }

    if let Some((conc, cref)) = concomitant {
        if !cref.radius_m.is_finite()
            || cref.radius_m <= 0.0
            || !cref.voxel_m.is_finite()
            || cref.voxel_m <= 0.0
        {
            return Err(crate::error::Kind::Usage
                .error("concomitant reference radius and voxel size must be positive and finite"));
        }
        report.concomitant = Some(conc.analyze(seq, cref.radius_m, cref.voxel_m));
    }

    Ok(report)
}

/// Screens T/R switching dead times and RF ringdown times from `Coil` and/or Pulseq `[DEFINITIONS]`
/// (`RfDeadTime`, `RfRingdownTime`, `AdcDeadTime`, in seconds), including across the cycle wrap.
pub(super) fn check_tr_dead_times(
    seq: &Sequence,
    coil: &Coil,
    rejected: &mut Vec<String>,
    unknown: &mut Vec<String>,
    margins: &mut Vec<Margin>,
) {
    let parse_def = |key: &str| -> Result<Option<f64>, String> {
        let Some(raw) = seq.definitions.get(key) else { return Ok(None) };
        match raw.trim().parse::<f64>() {
            Ok(v) if v.is_finite() && v >= 0.0 => Ok(Some(v)),
            _ => Err(format!("definition {key} ('{raw}') is invalid")),
        }
    };
    let mut resolve = |coil_us: Option<f64>, def_key: &str| -> f64 {
        let mut req = 0.0_f64;
        if let Some(us) = coil_us {
            if !us.is_finite() || us < 0.0 {
                unknown.push(format!("coil limit for {def_key} ({us} us) is invalid"));
            } else {
                req = req.max(us * 1e-6);
            }
        }
        match parse_def(def_key) {
            Ok(Some(s)) => req = req.max(s),
            Ok(None) => {}
            Err(msg) => unknown.push(msg),
        }
        req
    };

    let rf_dead = resolve(coil.rf_dead_time_us, "RfDeadTime");
    let rf_ring = resolve(coil.rf_ringdown_time_us, "RfRingdownTime");
    let adc_dead = resolve(coil.adc_dead_time_us, "AdcDeadTime");

    // Reject simultaneous RF + ADC overlap in the same block unless the coil explicitly declares
    // full-duplex simultaneous TX/RX capability (e.g. SWIFT/ZTE).
    if !coil.full_duplex {
        for (bi, block) in seq.blocks.iter().enumerate() {
            if let (Some(ri), Some(ai)) = (block.rf, block.adc) {
                let rf = &seq.rf[ri];
                let adc = &seq.adc[ai];
                let (rf_a, rf_b) = (rf.delay, rf.delay + rf.rf.duration());
                let (adc_a, adc_b) = (adc.delay, adc.delay + adc.samples as f64 * adc.dwell);
                if rf_a < adc_b - 1e-9 && adc_a < rf_b - 1e-9 {
                    rejected.push(format!(
                        "simultaneous RF pulse and ADC readout overlap in block {}",
                        bi + 1
                    ));
                    break;
                }
            }
        }
    }

    if rf_dead == 0.0 && rf_ring == 0.0 && adc_dead == 0.0 {
        return;
    }

    // Collect absolute (start, end, is_rf) intervals across one cycle.
    let mut intervals: Vec<(f64, f64, bool)> = Vec::new();
    let mut t = 0.0_f64;
    let mut worst_ratio = 0.0_f64;
    let tol = 1e-9; // 1 ns rounding tolerance
    for (bi, block) in seq.blocks.iter().enumerate() {
        if let Some(ri) = block.rf {
            let ev = &seq.rf[ri];
            if rf_dead > 0.0 {
                let ratio = if ev.delay > 0.0 { rf_dead / ev.delay } else { f64::INFINITY };
                worst_ratio = worst_ratio.max(ratio);
                if ev.delay + tol < rf_dead {
                    rejected.push(format!(
                        "RF dead time in block {} is {:.1} us, at least {:.1} us required",
                        bi + 1,
                        ev.delay * 1e6,
                        rf_dead * 1e6
                    ));
                }
            }
            intervals.push((t + ev.delay, t + ev.delay + ev.rf.duration(), true));
        }
        if let Some(ai) = block.adc {
            let adc = &seq.adc[ai];
            if adc_dead > 0.0 {
                let ratio = if adc.delay > 0.0 { adc_dead / adc.delay } else { f64::INFINITY };
                worst_ratio = worst_ratio.max(ratio);
                if adc.delay + tol < adc_dead {
                    rejected.push(format!(
                        "ADC dead time in block {} is {:.1} us, at least {:.1} us required",
                        bi + 1,
                        adc.delay * 1e6,
                        adc_dead * 1e6
                    ));
                }
            }
            intervals.push((t + adc.delay, t + adc.delay + adc.samples as f64 * adc.dwell, false));
        }
        t += block.duration;
    }

    let cycle = t;
    if !intervals.is_empty() && cycle > 0.0 {
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n = intervals.len();
        for i in 0..n {
            let (_, end_a, a_is_rf) = intervals[i];
            let (next_start, _, b_is_rf) = if i + 1 < n {
                intervals[i + 1]
            } else {
                let (s, e, r) = intervals[0];
                (s + cycle, e + cycle, r)
            };
            let gap = next_start - end_a;
            if !a_is_rf {
                if b_is_rf && rf_dead > 0.0 {
                    let ratio = if gap > 0.0 { rf_dead / gap } else { f64::INFINITY };
                    worst_ratio = worst_ratio.max(ratio);
                    if gap + tol < rf_dead {
                        rejected.push(format!(
                            "T/R switching time after ADC to the next RF pulse is {:.1} us, at least {:.1} us required",
                            gap * 1e6,
                            rf_dead * 1e6
                        ));
                        break;
                    }
                }
                continue;
            }
            let req = rf_ring + if b_is_rf { rf_dead } else { adc_dead };
            if req > 0.0 {
                let ratio = if gap > 0.0 { req / gap } else { f64::INFINITY };
                worst_ratio = worst_ratio.max(ratio);
                if gap + tol < req {
                    let target = if b_is_rf { "next RF pulse" } else { "ADC readout" };
                    rejected.push(format!(
                        "T/R switching time after RF to the {target} is {:.1} us, at least {:.1} us required",
                        gap * 1e6,
                        req * 1e6
                    ));
                    break;
                }
            }
        }
    }

    margins.push(Margin {
        limit: "tr_dead_time",
        ratio: worst_ratio.is_finite().then_some(worst_ratio),
    });
}
