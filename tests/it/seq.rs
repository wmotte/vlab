//! The reader never panics and never accepts a file with a changed line silently.

use proptest::prelude::*;
use vlab::{
    error::Kind,
    seq::{
        RfUse,
        given::{Given, Object, parse_given},
        parse,
    },
};

/// Version 1.5: a block pulse of 1 ms, a trapezoid with an ADC, and a delay.
const FILE: &str = include_str!("../seq/small.seq");

#[test]
fn reads_the_small_file() {
    let s = parse(FILE, 7.0).unwrap();
    assert_eq!(s.blocks.len(), 3);
    assert!(s.signed);
    let energy = s.rf[0].rf.energy() * 1e12;
    assert!((energy / (11.743_f64.powi(2) * 1e-3) - 1.0).abs() < 1e-3, "{energy}");
}

#[test]
fn block_moments_integrate_partial_ramps_and_reject_bad_intervals() {
    let mut s = parse(FILE, 7.0).unwrap();
    let amp = 280_899.0;
    let end = s.blocks[1].duration;
    let [x, y, z] = s.gradient_moment(1, 0.0, end).unwrap();
    assert!((x - amp * 1.78e-3).abs() < 1e-10);
    assert_eq!((y, z), (0.0, 0.0));
    let ramp = s.gradient_moment(1, 0.0, 110e-6).unwrap()[0];
    assert!((ramp - amp * 110e-6 / 4.0).abs() < 1e-12);
    assert_eq!(s.gradient_moment(1, end, end).unwrap(), [0.0; 3]);
    assert_eq!(s.gradient_moment(0, 0.0, 1e-3).unwrap(), [0.0; 3]);
    for (from, to) in
        [(f64::NAN, end), (0.0, f64::INFINITY), (-0.01, 0.0), (end, 0.0), (0.0, 2.0 * end)]
    {
        assert!(s.gradient_moment(1, from, to).is_err());
    }
    assert!(s.gradient_moment(usize::MAX, 0.0, end).is_err());
    s.blocks[1].gradients[0] = Some(usize::MAX);
    assert!(s.gradient_moment(1, 0.0, end).is_err());
}

#[test]
fn carriage_returns_do_not_break_the_signature() {
    let windows = FILE.replace('\n', "\r\n");
    let (a, b) = (parse(FILE, 7.0).unwrap(), parse(&windows, 7.0).unwrap());
    assert!(a.signed && b.signed);
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
    let changed = windows.replacen("[VERSION]", "[VERSION] ", 1);
    assert!(changed != windows && parse(&changed, 7.0).is_err());
}

/// The user can fill a gap in a file but never contradict it.
#[test]
fn the_user_fills_gaps_only() {
    let read = |text: &str, given: Given| parse_given(text, 7.0, &given);
    let voxel = Given { voxel: Some([1e-3, 2e-3, 0.1953125e-3]), ..Default::default() };
    let s = read(FILE, voxel).unwrap();
    assert_eq!(s.definition_numbers("VoxelSize").unwrap(), [1e-3, 2e-3, 0.1953125e-3]);
    assert!(s.signed && s.object == Object::File);
    for size in [[0.0, 1.0, 1.0], [1.0, f64::NAN, 1.0], [1.0, 1.0, f64::INFINITY], [-1.0; 3]] {
        let e = read(FILE, Given { voxel: Some(size), ..Default::default() }).unwrap_err();
        assert_eq!(e.kind, Kind::Usage);
    }

    // The signature protects against a silent change, and the user can overrule it.
    let body = FILE.split("\n[SIGNATURE]").next().unwrap();
    let edited = FILE.replacen("[VERSION]", "# edited\n[VERSION]", 1);
    assert!(read(&edited, Given::default()).is_err());
    let s = read(&edited, Given { changed: true, ..Default::default() }).unwrap();
    assert!(!s.signed);

    let given =
        |uses: &[(Option<usize>, RfUse)]| Given { uses: uses.to_vec(), ..Default::default() };
    let known = parse(body, 7.0).unwrap();
    let number = known.rf_numbers[0];
    assert_ne!(known.rf[0].use_, RfUse::Undefined);
    for uses in [[(None, RfUse::Inversion)], [(Some(number), RfUse::Inversion)]] {
        assert_eq!(read(body, given(&uses)).unwrap_err().kind, Kind::Usage);
    }
    // The same file without a use for its pulse.
    let mut in_rf = false;
    let silent: String = body
        .lines()
        .map(|l| {
            in_rf = if l.starts_with('[') { l == "[RF]" } else { in_rf };
            let numbered = l.trim_start().starts_with(|c: char| c.is_ascii_digit());
            let cut = l.trim_end().rsplit_once(' ').map_or(l, |(a, _)| a);
            if in_rf && numbered { format!("{cut} u\n") } else { format!("{l}\n") }
        })
        .collect();
    assert_eq!(parse(&silent, 7.0).unwrap().rf[0].use_, RfUse::Undefined);
    for uses in [[(None, RfUse::Refocusing)], [(Some(number), RfUse::Refocusing)]] {
        assert_eq!(read(&silent, given(&uses)).unwrap().rf[0].use_, RfUse::Refocusing);
    }
    let both = [(Some(number), RfUse::Inversion), (None, RfUse::Refocusing)];
    assert_eq!(read(&silent, given(&both)).unwrap().rf[0].use_, RfUse::Inversion);
    for wrong in [
        [(Some(number + 1), RfUse::Inversion), (None, RfUse::Refocusing)],
        [(Some(number), RfUse::Inversion), (Some(number), RfUse::Refocusing)],
        [(None, RfUse::Inversion), (None, RfUse::Refocusing)],
        [(Some(number), RfUse::Undefined), (None, RfUse::Refocusing)],
    ] {
        assert_eq!(read(&silent, given(&wrong)).unwrap_err().kind, Kind::Usage);
    }
}

/// Time shape -1 means half the raster for a gradient. For an RF pulse Pulseq does not define it,
/// and PyPulseq 1.5 reads such a pulse on the whole raster. A reader that picked half the raster
/// made the pulse half as long as PyPulseq does, without a word.
#[test]
fn oversampled_rf_is_refused() {
    let text = "\
[VERSION]
major 1
minor 5
revision 0

[DEFINITIONS]
BlockDurationRaster 1e-05
GradientRasterTime 1e-05
RadiofrequencyRasterTime 1e-06

[BLOCKS]
1 10 1 0 0 0 0 0

[RF]
1 500 1 0 -1 5 0 0 0 0 0 e

[SHAPES]
shape_id 1
num_samples 20
1
0
0
17
";
    let error = parse(text, 7.0).unwrap_err();
    assert!(error.message.contains("gradients only"), "{error}");
    // The same samples with the default raster are read as 20 samples of 1 us.
    let s = parse(&text.replace("1 500 1 0 -1 5", "1 500 1 0 0 5"), 7.0).unwrap();
    assert_eq!(s.rf[0].rf.b1.len(), 20);
    assert!((s.rf[0].rf.duration() - 20e-6).abs() < 1e-15);
}

/// A frequency offset in the file runs the phase of the pulse up, also inside a sample that is
/// longer than the raster. The block pulse of the file is one sample of 1 ms; it gets steps of at
/// most 0.1 degree, so 1800 at 500 Hz and 18000 at -5000 Hz.
#[test]
fn a_frequency_offset_turns_the_phase_inside_a_sample() {
    let unsigned = &FILE[..FILE.find("\n[SIGNATURE]").unwrap()];
    let shifted = |hz: &str| {
        let text = unsigned.replace("1          500 1 2 3 500 0 0 0 0 0 r", hz);
        assert!(text != unsigned);
        parse(&text, 7.0).unwrap().rf[0].rf.clone()
    };
    let rf = shifted("1          500 1 2 3 500 0 0 0 500 0 r");
    assert_eq!(rf.b1.len(), 1800);
    for k in [0, 899, 1799] {
        let want = 2.0 * std::f64::consts::PI * 500.0 * (k as f64 + 0.5) * rf.dt;
        let (x, y) = rf.b1[k];
        assert!((y.atan2(x) - want).abs() < 1e-9, "sample {k}");
    }
    assert!((rf.mean_freq() - 500.0).abs() < 1e-6, "{}", rf.mean_freq());
    let far = shifted("1          500 1 2 3 500 0 0 0 -5000 0 r");
    assert_eq!(far.b1.len(), 18000);
    assert!((far.duration() - 1e-3).abs() < 1e-15);
    assert!((far.mean_freq() + 5000.0).abs() < 1e-6, "{}", far.mean_freq());
}

/// The small file without its signature, with one piece of text replaced.
fn changed(from: &str, to: &str) -> String {
    let text = &FILE[..FILE.find("\n[SIGNATURE]").unwrap()];
    assert_eq!(text.matches(from).count(), 1, "{from}");
    text.replace(from, to)
}

#[track_caller]
fn refused(text: &str, reason: &str) {
    let e = parse(text, 7.0).expect_err("an error");
    assert!(e.kind == Kind::File && e.message.contains(reason), "{e}");
}

const RF: &str = "1          500 1 2 3 500 0 0 0 0 0 r";

#[test]
fn extra_text_behind_the_version() {
    refused(&changed("minor 5", "minor 5 4"), "unexpected field");
}

#[test]
fn a_cycle_that_lasts_no_time() {
    // The safety module divided by it and reported a SAR of zero.
    let text = changed("TotalDuration 0.103", "TotalDuration 0");
    let blocks = text.find("1 100 ").unwrap()..text.find("# Format of RF").unwrap();
    let text = text.replace(&text[blocks], "1 0 0 0 0 0 0 0\n\n");
    refused(&text, "lasts 0 s");
}

#[test]
fn values_beyond_every_number() {
    // A frequency of 1e308 Hz gave a phase that is no number, and `vlab check` then saw no RF at
    // all in a pulse of 11.7 mT.
    refused(&changed(RF, "1 500000 1 2 3 500 0 0 0 1e308 0 r"), "out of range");
}

#[test]
fn a_small_file_that_asks_for_much_memory() {
    // Each shape is small enough, but not all of them together.
    let shape = |i| format!("\nshape_id {i}\nnum_samples 5000000\n0\n0\n4999998\n");
    let text = FILE[..FILE.find("\n[SIGNATURE]").unwrap()].to_string();
    assert!(parse(&(text.clone() + &shape(4)), 7.0).is_ok());
    refused(&(text + &(4..8).map(shape).collect::<String>()), "in total");
    // A shaped pulse with a huge frequency offset explodes its raster subdivision.
    let shaped = changed("shape_id 1\nnum_samples 2\n1\n1", "shape_id 1\nnum_samples 2\n0.5\n1");
    refused(&shaped.replace(RF, "1 500 1 2 0 1 0 0 0 1e11 0 r"), "in total");
    // In contrast, a constant 3 s CW off-resonance block pulse stays one carrier-frame sample.
    let cw = changed("1 100   1", "1 300000 1")
        .replace("TotalDuration 0.103", "TotalDuration 3.102")
        .replace("shape_id 3\nnum_samples 2\n0\n1000", "shape_id 3\nnum_samples 2\n0\n3000000")
        .replace(RF, "1 100 1 2 3 1500000 0 0 0 5000 0 s");
    let cw_seq = parse(&cw, 7.0).expect("3 s CW off-resonance block parses in O(1) memory");
    assert!(cw_seq.rf[0].is_carrier_block());
    assert_eq!(cw_seq.rf[0].rf.b1.len(), 1);
    assert!((cw_seq.rf[0].rf.duration() - 3.0).abs() < 1e-12);
    refused(&changed("1 64 20000 300", "1 900000000000 0.000001 300"), "in total");
}

#[test]
fn half_a_raster_needs_version_1_5() {
    let old = FILE[..FILE.find("\n[SIGNATURE]").unwrap()]
        .replace("minor 5", "minor 4")
        .replace(RF, "1 500 1 2 3 0 0 0")
        .replace("1 64 20000 300 0 0 0 0 0", "1 64 20000 300 0 0")
        .replace("[TRAP]\n 1 ", "[GRADIENTS]\n2 1000 1 TIME 0\n[TRAP]\n 1 ");
    assert!(parse(&old.replace("TIME", "0"), 7.0).is_ok());
    refused(&old.replace("TIME", "-1"), "from Pulseq 1.5");
}

proptest! {
    #[test]
    fn arbitrary_text_never_panics(text in "\\PC*") {
        let _ = parse(&text, 7.0);
    }

    /// With the signature in place every change is noticed.
    #[test]
    fn a_changed_character_is_noticed(at in 0..FILE.len(), digit in 0..10_u8) {
        let end = FILE.find("\n[SIGNATURE]").unwrap();
        let at = at % end;
        let mut bytes = FILE.as_bytes().to_vec();
        prop_assume!(bytes[at] != b'0' + digit && bytes[at] != b'\n');
        bytes[at] = b'0' + digit;
        prop_assert!(parse(&String::from_utf8(bytes).unwrap(), 7.0).is_err());
    }

    /// Without it the reader may accept the file, but must not panic.
    #[test]
    fn a_changed_field_without_signature_never_panics(at in 0..FILE.len(), new in "[-0-9a-z. ]{1,12}") {
        let end = FILE.find("\n[SIGNATURE]").unwrap();
        let mut text = FILE[..end].to_string();
        text.replace_range(at % end..(at % end + 1), &new);
        let _ = parse(&text, 7.0).map(|s| vlab::safety::check(&s, &vlab::safety::Coil::default()));
    }
}

/// The small file with an extension list and its tables; block 3 uses extension 1.
fn extended(list: &str, tables: &str) -> String {
    changed("3 10000   0   0   0   0  0  0", "3 10000   0   0   0   0  0  1")
        .replace("# Sequence Shapes", &format!("[EXTENSIONS]\n{list}\n{tables}\n"))
}

#[test]
fn extensions_that_lead_nowhere_are_refused() {
    let label = "extension LABELSET 1\n1 3 LIN\n";
    let ok = parse(&extended("1 1 1 0", label), 7.0).unwrap();
    assert_eq!(ok.block_labels[2].lin, 3);
    let once = parse(&extended("1 1 1 0", "extension LABELSET 1\n1 2 ONCE\n"), 7.0).unwrap();
    assert_eq!(once.block_labels[2].once, 2);
    for (list, tables, reason) in [
        ("1 7 1 0", "", "type 7 does not exist"),
        ("1 1 5 0", label, "row 5 of type 1"),
        ("1 1 1 99", label, "next extension 99"),
        ("1 1 1 0", "extension LABELSET\n1 3 LIN\n", "one type number"),
        ("1 1 1 0", "extension LABELSET 0\n1 3 LIN\n", "one type number"),
        ("1 1 1 0", "extension LABELSET 1\n1 3 LIN\nextension TRIGGERS 1\n1 1 1 0 0\n", "twice"),
        ("1 1 1 0", "extension LABELSET 1\n1 3 LIN\nextension LABELSET 2\n1 3 LIN\n", "twice"),
        ("1 1 1 0", "extension LABELSET 1\n1 3 LIN\n1 4 LIN\n", "twice"),
        ("1 1 1 0", "extension LABELSET 1\n1 1e12 LIN\n", "label value"),
        ("1 1 1 0", "extension LABELSET 1\n1 2.6 LIN\n", "label value"),
        ("1 1 1 0", "extension SOFT_DELAY 1\n1 0 100 0 TE\n", "factor 0"),
        ("1 1 1 0", "extension TRIGGERS 1\n1 1 1 -500 10\n", "negative time"),
        ("1 1 1 0", "extension TRIGGERS 1\n1 1 1 500 -10\n", "negative time"),
    ] {
        refused(&extended(list, tables), reason);
    }
    // A row that no block reaches changes nothing: taking the shims off a file leaves such rows.
    assert!(parse(&extended("1 1 1 0\n2 91 1 0", label), 7.0).is_ok());
}

/// A label steers the reconstruction and no pulse, so an unknown one is reported, not refused.
#[test]
fn unknown_labels_are_reported() {
    let text = extended("1 1 1 0", "extension LABELSET 1\n1 3 FOO\n2 1 NOISE\n3 1 LIN\n");
    assert!(parse(&text, 7.0).is_ok());
    assert_eq!(vlab::seq::unknown_labels(&text), ["FOO"]);
    assert!(vlab::seq::unknown_labels(FILE).is_empty());
}

/// The signature covers only what stands before it.
#[test]
fn nothing_may_follow_the_signature() {
    let more = format!("{FILE}\nextension LABELSET 1\n1 9 SLC\n");
    refused(&more, "follows [SIGNATURE]");
    let given = Given { changed: true, ..Default::default() };
    assert!(!parse_given(&more, 7.0, &given).unwrap().signed);
}

#[test]
fn a_total_duration_that_is_no_number() {
    for value in ["nan", "inf", "abc", "", "0.103 0.103"] {
        refused(&changed("TotalDuration 0.103", &format!("TotalDuration {value}")), "one number");
    }
}

#[test]
fn a_version_number_beyond_32_bits() {
    refused(&changed("minor 5", "minor 4294967301"), "too large");
}

/// In version 1.3 every shape holds differences, also one with as many numbers as samples.
#[test]
fn version_1_3_always_packs_its_shapes() {
    let text = "[VERSION]\nmajor 1\nminor 3\nrevision 1\n[BLOCKS]\n1 0 1 0 0 0 0\n2 0 0 0 0 0 1\n\
                [RF]\n1 100 1 0 0 0 0\n[ADC]\n1 1 1000 0 0 0\n\
                [SHAPES]\nshape_id 1\nnum_samples 6\n0.1\n0.4\n0.5\n-0.2\n-0.3\n-0.5\n";
    let read = vlab::seq::saturation::parse(text, 7.0, vlab::GAMMA_HZ_PER_T).unwrap();
    let hz: Vec<f64> = read.envelopes[0].iter().map(|r| r.0).collect();
    assert_eq!(hz.len(), 6);
    for (got, want) in hz.iter().zip([10.0, 50.0, 100.0, 80.0, 50.0, 0.0]) {
        assert!((got - want).abs() < 1e-9, "{hz:?}");
    }
}

/// In version 1.3 the samples lie halfway the raster and the first one starts from zero. Without
/// a delay that start was missing: the gradient seemed to jump and the slew rate was infinite.
#[test]
fn version_1_3_free_gradients_start_from_zero() {
    let slew = |delay: &str| {
        // 10, 18 and 8 mT/m, as differences.
        let text = format!(
            "[VERSION]\nmajor 1\nminor 3\nrevision 1\n[BLOCKS]\n1 0 0 1 0 0 0\n\
             [GRADIENTS]\n1 851551.6 1 {delay}\n\
             [SHAPES]\nshape_id 1\nnum_samples 3\n0.5\n0.4\n-0.5\n"
        );
        let s = parse(&text, 7.0).unwrap();
        vlab::safety::check(&s, &Default::default()).slew_max_t_per_m_per_s
    };
    // 10 mT/m in half a raster of 10 us.
    assert!((slew("0") - 2000.0).abs() < 1e-2, "{}", slew("0"));
    assert!((slew("10") - 2000.0).abs() < 1e-2, "{}", slew("10"));
}

/// Version 1.3 may leave out the extension column; text in its place used to count as no extension.
#[test]
fn version_1_3_refuses_garbage_in_the_extension_column() {
    let file = |last: &str| {
        format!(
            "[VERSION]\nmajor 1\nminor 3\nrevision 1\n[BLOCKS]\n1 0 0 0 0 0 1{last}\n\
             [ADC]\n1 1 1000 0 0 0\n"
        )
    };
    parse(&file(""), 7.0).unwrap();
    parse(&file(" 0"), 7.0).unwrap();
    refused(&file(" abc"), "not a valid id");
}

/// Many amplitudes on one packed shape are many envelopes: they count together.
#[test]
fn a_small_saturation_file_that_asks_for_much_memory() {
    let file = |pulses: usize| {
        let rows: String = (1..=pulses).map(|i| format!("{i} {} 1 0 0 0 0 0\n", 100 + i)).collect();
        format!(
            "[VERSION]\nmajor 1\nminor 4\nrevision 1\n[DEFINITIONS]\n\
             RadiofrequencyRasterTime 1e-06\nGradientRasterTime 1e-05\nBlockDurationRaster 1e-05\n\
             [BLOCKS]\n1 200000 1 0 0 0 0 0\n2 1 0 0 0 0 1 0\n[RF]\n{rows}\
             [ADC]\n1 1 1000 0 0 0\n\
             [SHAPES]\nshape_id 1\nnum_samples 1000000\n1e-6\n1e-6\n999998\n"
        )
    };
    let read = |text: &str| vlab::seq::saturation::parse(text, 3.0, vlab::GAMMA_HZ_PER_T);
    assert!(read(&file(2)).is_ok());
    let e = read(&file(25)).unwrap_err();
    assert!(e.message.contains("in total"), "{e}");
}

#[test]
fn pulseq_1_5_1_rotations_rotate_block_gradients_and_reject_bad_matrices_and_rf_adc_overlap() {
    // Minimal Pulseq 1.5.1 sequence with an X-gradient trapezoid rotated 90 deg about Z
    // via both a unit quaternion (block 1) and an explicit 3x3 matrix (block 2).
    let base = |ext_table: &str| {
        format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 1\n\
             [DEFINITIONS]\nAdcRasterTime 1e-07\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\nBlockDurationRaster 1e-05\n\
             [BLOCKS]\n\
             1 100 0 1 0 0 0 1\n\
             2 100 0 1 0 0 0 2\n\
             [TRAP]\n\
             1 100000 100 800 100 0\n\
             [EXTENSIONS]\n\
             1 1 1 0\n\
             2 1 2 0\n\
             {ext_table}\n"
        )
    };
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let valid_rot = format!(
        "extension ROTATIONS 1\n\
         1 {s:.12} 0 0 {s:.12}\n\
         2 0 -1 0 1 0 0 0 0 1"
    );
    let seq = parse(&base(&valid_rot), 7.0).expect("valid ROTATIONS extension");
    assert_eq!(seq.rotations.len(), 2);
    // Logical +X gradient rotated +90 deg around Z becomes physical +Y gradient in both blocks.
    for b_idx in [0, 1] {
        assert!(seq.blocks[b_idx].gradients[0].is_none(), "block {b_idx} gx must be zeroed");
        let gy_idx = seq.blocks[b_idx].gradients[1].expect("block gy present");
        let peak_gy = seq.gradients[gy_idx].iter().map(|&(_, g)| g).fold(0.0_f64, f64::max);
        let expected_t_m = 100_000.0 / vlab::GAMMA_HZ_PER_T;
        assert!(
            (peak_gy - expected_t_m).abs() < 1e-9,
            "block {b_idx}: gy={peak_gy}, expected {expected_t_m}"
        );
    }

    // Reflection (det = -1) and non-orthogonal matrices must be refused.
    for bad in [
        "extension ROTATIONS 1\n1 -1 0 0 0 1 0 0 0 1\n2 1 0 0 0",
        "extension ROTATIONS 1\n1 2 0 0 0 1 0 0 0 1\n2 1 0 0 0",
        "extension ROTATIONS 1\n1 0 0 0 0\n2 1 0 0 0",
    ] {
        assert!(parse(&base(bad), 7.0).is_err(), "expected refusal for: {bad}");
    }

    // Simultaneous RF + ADC overlap in the same block must be refused by signal::Program
    // (with Kind::Refused) and rejected by safety::check.
    let overlap = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-07
BlockDurationRaster 1e-05
GradientRasterTime 1e-05
RadiofrequencyRasterTime 1e-06
VoxelSize 0.001 0.001 0.001
[BLOCKS]
1 100 1 0 0 0 1 0
[RF]
1 100 1 0 0 50 0 0 0 0 0 e
[ADC]
1 10 10000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 200
1
0
0
197
";
    // Simultaneous RF + ADC overlap (SWIFT/ZTE) is now sliced in `signal::Program`, while
    // `safety::check` continues to reject it unless the coil explicitly sets `full_duplex: true`.
    let seq_overlap = parse(overlap, 7.0).unwrap();
    let prog = vlab::signal::Program::new(&seq_overlap).expect("overlap sliced cleanly in Program");
    assert_eq!(prog.readouts.len(), 10);
    let rep = vlab::safety::check(&seq_overlap, &vlab::safety::Coil::default());
    assert_eq!(rep.verdict, vlab::safety::Verdict::Rejected);
    assert!(
        rep.reasons.iter().any(|r| r.contains("overlap in block")),
        "reasons: {:?}",
        rep.reasons
    );
}

/// Four samples, two of them within an excitation of 1 ms and 36 degrees whose phase the receiver
/// shares. `vlab signal` once turned the signal by that phase. `vlab pdg` gave the first sample the
/// signal after the whole pulse, 0.588, and `vlab compartment` gave the later ones no signal.
#[test]
fn a_readout_during_the_pulse_is_followed_or_refused() {
    use vlab::{compartment, mrs, pdg, signal, tissue::Tissue};
    let file = |phase: f64| {
        let text = format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-07\n\
             BlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\n\
             VoxelSize 0.001 0.001 0.001\n[BLOCKS]\n1 300 1 0 0 0 1 0\n\
             [RF]\n1 100.0 1 0 0 500 0 0 0 0 {phase} e\n[ADC]\n1 4 300000 200 0 0 0 {phase} 0\n\
             [SHAPES]\nshape_id 1\nnum_samples 1000\n1\n0\n0\n997\n"
        );
        parse(&text, 7.0).unwrap()
    };
    let water = Tissue::water(1.0, 100.0, 100.0, 100.0);
    let one = signal::Settings { cycles: Some(1), ..Default::default() };
    for phase in [0.0, 0.7] {
        let program = signal::Program::with_all_samples(&file(phase)).unwrap();
        let got = signal::simulate(&program, &water.pools, &one).unwrap().transverse;
        for ((re, im), ms) in got.into_iter().zip([0.35, 0.65, 0.95, 1.0]) {
            let want = (std::f64::consts::TAU * 0.1 * ms).sin();
            assert!((re - want).abs() < 1e-4 && im.abs() < 1e-4, "{phase} rad, {ms} ms: {re} {im}");
        }
    }

    let seq = file(0.0);
    let err = pdg::simulate(&seq, &water.pools, 0.0, &Default::default()).err().unwrap();
    assert!(err.message.contains("during the pulse"), "{err}");
    let err = compartment::Experiment::new(&seq).err().unwrap();
    assert!(err.message.contains("during the pulse"), "{err}");
    let err = compartment::Experiment::at_places(&seq, vec![[0.0; 3]]).err().unwrap();
    assert!(err.message.contains("during the pulse"), "{err}");
    let voxel =
        mrs::MrsVoxelQuery { voxel_idx: 0, pos_m: [0.0; 3], b0_hz: 0.0, b1_rel: 1.0, weight: 1.0 };
    let creatine = mrs::preset("creatine").unwrap();
    let err =
        mrs::simulate_sequence_kspace(&creatine, &seq, Default::default(), &[voxel], &[], &[], 0)
            .err()
            .unwrap();
    assert!(err.message.contains("during the pulse"), "{err}");
}

/// Migrated from `test_check.py`: all 14 damaged Pulseq variants, unsigned marking, and unknown coil fields.
#[test]
fn damaged_pulseq_files_unsigned_flag_and_unknown_coil_fields_rejected() {
    let unsigned = FILE.split("\n[SIGNATURE]").next().unwrap().to_string() + "\n";
    let parsed_unsigned = parse(&unsigned, 7.0).expect("unsigned valid file parses");
    assert!(!parsed_unsigned.signed);

    let cases: [(&str, String); 14] = [
        (
            "one number changed, signature kept",
            FILE.replacen("RadiofrequencyRasterTime 1e-06", "RadiofrequencyRasterTime 2e-06", 1),
        ),
        ("empty", String::new()),
        ("not a sequence", "hello\n".to_string()),
        ("cut off half way", unsigned[..unsigned.len() / 2].to_string()),
        ("version 1.3", unsigned.replacen("minor 5", "minor 3", 1)),
        ("version 2.0", unsigned.replacen("major 1", "major 2", 1)),
        ("unknown section", format!("{unsigned}\n[MAGIC]\n1 2 3\n")),
        ("unknown extension", format!("{unsigned}\nextension MYSTERY_EXT 9\n1 1 0 0 0\n")),
        ("section twice", format!("{unsigned}\n[ADC]\n")),
        ("no raster", unsigned.replacen("GradientRasterTime", "Raster", 1)),
        ("wrong total duration", unsigned.replacen("TotalDuration ", "TotalDuration 9", 1)),
        ("no shapes", unsigned.split("[SHAPES]").next().unwrap().to_string()),
        ("not a number", unsigned.replacen("num_samples 2", "num_samples two", 1)),
        ("infinite", unsigned.replacen("num_samples 2", "num_samples 2\ninf", 1)),
    ];
    for (name, damaged) in cases {
        assert_ne!(damaged, FILE, "damage case {name} was a no-op");
        assert!(parse(&damaged, 7.0).is_err(), "expected parse error for damaged case '{name}'");
    }

    // Unknown field in coil JSON must be rejected by serde(deny_unknown_fields).
    let bad_coil = r#"{"sar_head_w_per_kg_per_ut2": 2.5, "transmit_channels": 1, "limit": 9}"#;
    assert!(serde_json::from_str::<vlab::safety::Coil>(bad_coil).is_err());
}
