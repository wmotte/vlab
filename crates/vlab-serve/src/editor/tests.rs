//! The designs of the menu against their own promises, and files against their import.

use super::{
    api,
    compile::{Compiled, compile},
    import::import,
    project::{Node, Project},
    view::{View, view},
};
use serde_json::{Value, json};
use vlab_core::seq::{self, Sequence};
use vlab_image::{ImageSettings, brain_slice, simulate_image};

fn template(key: &str) -> Project {
    let text = api::TEMPLATES.iter().find(|t| t.0 == key).expect("template").1;
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{key}: {e}"))
}

fn made(project: &Project) -> (Compiled, Sequence, View) {
    let c = compile(project).unwrap_or_else(|p| panic!("{}: {p:?}", project.name));
    let s = seq::parse(&c.text, project.field_t)
        .unwrap_or_else(|e| panic!("{}: {}", project.name, e.message));
    let v = view(&s);
    (c, s, v)
}

fn param(p: &Project, c: &Compiled, name: &str) -> f64 {
    c.params[p.params.iter().position(|q| q.name == name).expect(name)]
}

fn post(f: fn(&[u8]) -> Result<Value, vlab_core::error::Error>, body: &Value) -> Value {
    f(body.to_string().as_bytes()).unwrap_or_else(|e| panic!("{}", e.message))
}

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let dot = |x: &[f64], mx: f64, y: &[f64], my: f64| {
        x.iter().zip(y).map(|(x, y)| (x - mx) * (y - my)).sum::<f64>()
    };
    dot(a, ma, b, mb) / (dot(a, ma, a, ma) * dot(b, mb, b, mb)).sqrt()
}

#[test]
fn every_template_keeps_its_times_and_the_limits_of_the_gradients() {
    for (key, _) in api::TEMPLATES {
        let p = template(key);
        let (c, s, v) = made(&p);
        assert!(s.signed, "{key} is not signed");
        assert!(c.warnings.is_empty(), "{key}: {:?}", c.warnings);
        let near = |got: Option<f64>, name: &str| {
            let (got, want) = (got.unwrap_or(f64::NAN), param(&p, &c, name));
            assert!((got - want).abs() < 0.011, "{key}: {name} is {got}, not {want}");
        };
        if matches!(key, "gre" | "se") {
            near(v.timing.te_ms, "te");
        }
        if matches!(key, "gre" | "se" | "tse" | "ir") {
            near(v.timing.tr_ms.map(|t| t[0]), "tr");
            near(v.timing.tr_ms.map(|t| t[1]), "tr");
        }
        if key == "ir" {
            near(v.timing.ti_ms, "ti");
        }
        if key == "tse" || key == "rat" {
            // The centre of k-space sits in the fifth echo.
            assert!((v.timing.te_ms.unwrap() - 50.0).abs() < 0.011, "{:?}", v.timing);
        }
        if key == "bssfp" {
            let [first, last] = v.timing.tr_ms.unwrap();
            assert!((first - 2.5).abs() < 0.011 && (last - 5.0).abs() < 0.011, "{:?}", v.timing);
            // Nothing may be left at the end of a repetition.
            let period = s.blocks.len() - 6;
            for axis in 0..3 {
                let left: f64 = s.blocks[period..]
                    .iter()
                    .map(|b| vlab_core::echo::moments(&s, b, 0.0, b.duration)[axis])
                    .sum();
                assert!(left.abs() < 1e-3, "axis {axis} keeps {left} cycles/m");
            }
        }
        let answer = post(
            api::compile,
            &json!({"project": p, "hardware": {"scanner": if key == "rat" { "7t-rat" } else { "7t" }}}),
        );
        let safety = &answer["safety"];
        assert_eq!(safety["verdict"], "not_rejected", "{key}: {safety}");
        if key == "rat" {
            continue;
        }
        assert!(safety["gradient_max_mt_per_m"].as_f64().unwrap() <= 40.0, "{key}: {safety}");
        assert!(safety["slew_max_t_per_m_per_s"].as_f64().unwrap() <= 200.0, "{key}: {safety}");
    }
}

/// The diagram adds up gradients in its own way; the image engine must see the same positions.
#[test]
fn kspace_of_the_diagram_matches_the_image_engine() {
    for key in ["gre", "se", "tse", "epi", "spiral"] {
        let mut p = template(key);
        p.params.iter_mut().filter(|q| q.name == "dummies").for_each(|q| q.value = 1.0.into());
        let (c, s, v) = made(&p);
        assert_eq!(v.kspace.stride, 1);
        let phantom = brain_slice([4, 4, 1], c.fov_mm.map(|f| f * 1e-3), None, false, false);
        let settings = ImageSettings { one_pool: true, ..ImageSettings::default() };
        let r = simulate_image(&s, &phantom.unwrap(), &settings).unwrap();
        assert_eq!(r.k_per_m.len(), v.kspace.k[0].len(), "{key}");
        let worst = (0..r.k_per_m.len())
            .flat_map(|i| (0..2).map(move |a| (i, a)))
            .map(|(i, a)| (r.k_per_m[i][a] - v.kspace.k[a][i]).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-3, "{key}: {worst} cycles/m apart");
    }
}

#[test]
fn a_scan_shows_the_phantom_for_every_template() {
    for (key, _) in api::TEMPLATES {
        let mut p = template(key);
        for q in &mut p.params {
            match q.name.as_str() {
                "nx" | "ny" => q.value = 32.0.into(),
                "etl" | "arms" => q.value = 4.0.into(),
                "dummies" if !["tse", "rat"].contains(&key) => q.value = 60.0.into(),
                "spokes" => q.value = 51.0.into(),
                _ => {}
            }
        }
        let (c, _, _) = made(&p);
        let r = post(
            api::scan,
            &json!({"seq_text": c.text, "field_t": p.field_t, "fov_mm": c.fov_mm,
                    "matrix": c.matrix, "phantom": "sphere", "points": [1, 17]}),
        );
        let list = |name: &str| -> Vec<f64> {
            r[name].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
        };
        let (image, truth) = (list("magnitude"), list("truth"));
        let same = correlation(&image, &truth);
        assert!(same > 0.9, "{key}: correlation {same}");
        // A mirrored or shifted image of the round phantom would still pass, so check its place.
        let n = 32;
        let shift = |v: &[f64]| {
            let sum: f64 = v.iter().sum();
            let along = |f: &dyn Fn(usize) -> usize| {
                v.iter().enumerate().map(|(i, v)| v * f(i) as f64).sum::<f64>() / sum
            };
            [along(&|i| i % n), along(&|i| i / n)]
        };
        let (a, b) = (shift(&image), shift(&truth));
        assert!((a[0] - b[0]).abs() < 0.5 && (a[1] - b[1]).abs() < 0.5, "{key}: {a:?} {b:?}");
    }
}

/// T2 weighting orders the tissues of the rat brain: fluid, grey matter, white matter.
#[test]
fn a_scan_of_the_rat_brain_has_its_contrast() {
    let mut p = template("rat");
    p.params
        .iter_mut()
        .filter(|q| ["nx", "ny"].contains(&&*q.name))
        .for_each(|q| q.value = 48.0.into());
    let (c, _, _) = made(&p);
    let body = |fov: f64| {
        json!({"seq_text": c.text, "field_t": p.field_t, "fov_mm": [fov, fov, 1.0],
               "matrix": c.matrix, "phantom": "rat-brain", "points": [1, 17]})
    };
    let r = post(api::scan, &body(19.2));
    let list = |name: &str| -> Vec<f64> {
        r[name].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let (image, truth, grid) = (list("magnitude"), list("truth"), list("kspace"));
    let mean = |m0: f64| {
        let v: Vec<f64> =
            image.iter().zip(&truth).filter(|(_, t)| **t == m0).map(|(m, _)| *m).collect();
        assert!(v.len() > 10, "{} voxels with water content {m0}", v.len());
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (fluid, cortex, white) = (mean(1.0), mean(0.81), mean(0.71));
    assert!(fluid > 1.3 * cortex && cortex > 1.1 * white, "{fluid} {cortex} {white}");
    // The strongest sample lies in the middle of k-space.
    let top = (0..grid.len()).max_by(|a, b| grid[*a].total_cmp(&grid[*b])).unwrap();
    assert!((top % 48).abs_diff(24) <= 1 && (top / 48).abs_diff(24) <= 1, "peak at {top}");
    // At the scale of a human head the brain would cover a few voxels.
    let too_wide = api::scan(&serde_json::to_vec(&body(220.0)).unwrap()).unwrap_err();
    assert!(too_wide.message.contains("60 mm"), "{}", too_wide.message);
}

/// Without a preparation shot, the first shot of the rat scan is brighter than the others. It fills
/// every twelfth line, which draws repeated lines above and below the ventricles.
#[test]
fn one_preparation_shot_brings_the_rat_scan_to_its_steady_state() {
    let lines = |dummies: f64| -> Vec<f64> {
        let mut p = template("rat");
        for q in &mut p.params {
            match q.name.as_str() {
                "nx" | "ny" => q.value = 32.0.into(),
                "dummies" => q.value = dummies.into(),
                _ => {}
            }
        }
        let (c, _, _) = made(&p);
        let r = post(
            api::scan,
            &json!({"seq_text": c.text, "field_t": p.field_t, "fov_mm": c.fov_mm,
                    "matrix": c.matrix, "phantom": "rat-brain", "points": [1, 9]}),
        );
        let grid: Vec<f64> =
            r["kspace"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        grid.chunks(32).map(|l| l.iter().map(|v| v * v).sum::<f64>().sqrt()).collect()
    };
    let steady = lines(3.0);
    let worst =
        |v: &[f64]| v.iter().zip(&steady).map(|(a, b)| (a / b - 1.0).abs()).fold(0.0, f64::max);
    let (none, one) = (worst(&lines(0.0)), worst(&lines(1.0)));
    assert!(none > 0.1 && one < 0.05, "without {none}, with one {one}");
    assert_eq!(param(&template("rat"), &made(&template("rat")).0, "dummies"), 1.0);
}

#[test]
fn the_noise_of_a_scan_has_the_stated_size() {
    let p = template("se");
    let (c, _, _) = made(&p);
    let scan = |snr: f64| {
        let r = post(
            api::scan,
            &json!({"seq_text": c.text, "field_t": 7.0, "fov_mm": c.fov_mm, "matrix": c.matrix,
                    "phantom": "sphere", "points": [1, 1], "snr": snr}),
        );
        let part = |name: &str| -> Vec<f64> {
            r[name].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
        };
        let (m, phase) = (part("magnitude"), part("phase"));
        m.iter().zip(phase).map(|(m, p)| m * p.to_radians().cos()).collect::<Vec<_>>()
    };
    let (clean, noisy) = (scan(0.0), scan(20.0));
    let n = clean.len() as f64;
    let std = (clean.iter().zip(&noisy).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n).sqrt();
    assert!((std * 20.0 - 1.0).abs() < 0.05, "noise of {std}, wanted 0.05");
}

/// Same samples, amplitudes, times and phases after opening and saving a file.
fn same(a: &Sequence, b: &Sequence, what: &str) {
    assert_eq!(a.blocks.len(), b.blocks.len(), "{what}");
    let near = |x: f64, y: f64, scale: f64, name: &str| {
        assert!((x - y).abs() <= 1e-9 * scale.max(x.abs()), "{what}: {name} {x} became {y}");
    };
    for (nr, (p, q)) in a.blocks.iter().zip(&b.blocks).enumerate() {
        let at = |name: &str| format!("block {} {name}", nr + 1);
        near(p.duration, q.duration, 1e-3, &at("duration"));
        assert_eq!(p.rf.is_some(), q.rf.is_some(), "{what}: {}", at("rf"));
        if let (Some(i), Some(j)) = (p.rf, q.rf) {
            let (e, f) = (&a.rf[i], &b.rf[j]);
            assert_eq!(e.use_, f.use_);
            near(e.delay, f.delay, 1e-3, &at("rf delay"));
            near(e.center_time(), f.center_time(), 1e-3, &at("rf centre"));
            near(e.rf.dt, f.rf.dt, 1e-6, &at("rf step"));
            assert_eq!(e.rf.b1.len(), f.rf.b1.len());
            for (u, v) in e.rf.b1.iter().zip(&f.rf.b1) {
                near(u.0, v.0, 1e-5, &at("rf x"));
                near(u.1, v.1, 1e-5, &at("rf y"));
            }
        }
        for axis in 0..3 {
            let wave =
                |s: &Sequence, g: Option<usize>| g.map_or(Vec::new(), |g| s.gradients[g].clone());
            let (u, v) = (wave(a, p.gradients[axis]), wave(b, q.gradients[axis]));
            // A gradient of zero strength is left out on saving.
            if v.is_empty() {
                assert!(u.iter().all(|p| p.1 == 0.0), "{what}: {}", at("lost a gradient"));
                continue;
            }
            assert_eq!(u.len(), v.len(), "{what}: {}", at("gradient"));
            for (x, y) in u.iter().zip(&v) {
                near(x.0, y.0, 1e-3, &at("gradient time"));
                near(x.1, y.1, 1e-3, &at("gradient"));
            }
        }
        assert_eq!(p.adc.is_some(), q.adc.is_some(), "{what}: {}", at("adc"));
        if let (Some(i), Some(j)) = (p.adc, q.adc) {
            let (e, f) = (&a.adc[i], &b.adc[j]);
            assert_eq!(e.samples, f.samples);
            for (x, y, name) in [
                (e.dwell, f.dwell, "dwell"),
                (e.delay, f.delay, "delay"),
                (e.freq, f.freq, "frequency"),
                (e.phase, f.phase, "phase"),
            ] {
                near(x, y, 1e-6, &at(name));
            }
            assert_eq!(a.adc_phase_mod(i), b.adc_phase_mod(j));
        }
    }
    assert_eq!(a.block_labels, b.block_labels, "{what}: labels");
    assert_eq!(a.triggers, b.triggers, "{what}: triggers");
    assert_eq!(a.soft_delays, b.soft_delays, "{what}: soft delays");
}

#[test]
fn files_survive_opening_and_saving() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/seq");
    let mut texts: Vec<(String, String)> = std::fs::read_dir(root)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|f| f.extension().is_some_and(|e| e == "seq"))
        .map(|f| (f.display().to_string(), std::fs::read_to_string(&f).unwrap()))
        .collect();
    assert!(texts.len() >= 5);
    for (key, _) in api::TEMPLATES {
        texts.push((key.into(), made(&template(key)).0.text));
    }
    // Offsets, a phase shape, uneven gradient times, a modulated readout and extensions.
    texts.push((
        "everything".into(),
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-7\n\
         BlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n\
         FOV 0.2 0.2 0.004\nName odd\nMine a b\n[BLOCKS]\n1 100 1 1 2 0 0 1\n2 200 0 0 0 3 1 2\n\
         [RF]\n1 250.5 1 2 0 2 100 1.5 0.25 310.25 1.25 e\n\
         [GRADIENTS]\n1 1000 0 200 3 4 20\n2 -5000 -100 -300 5 0 10\n\
         [TRAP]\n3 123456.7 110 520 130 40\n\
         [ADC]\n1 4 12300 33 0.5 0.1 -77.5 0.3 6\n\
         [EXTENSIONS]\n1 1 1 0\n2 2 1 0\nextension LABELSET 1\n1 5 LIN\n\
         extension TRIGGERS 2\n1 1 1 0 50\n\
         [SHAPES]\nshape_id 1\nnum_samples 4\n0.5\n1\n1\n0.5\n\
         shape_id 2\nnum_samples 4\n0\n0.1\n0.2\n0.4\n\
         shape_id 3\nnum_samples 3\n0\n1\n0.2\nshape_id 4\nnum_samples 3\n0\n7\n20\n\
         shape_id 5\nnum_samples 10\n0.1\n0.1\n8\n\
         shape_id 6\nnum_samples 4\n0\n0.5\n1\n0.25\n"
            .into(),
    ));
    // Version 1.4 has no edges, centres or uses.
    texts.push((
        "1.4".into(),
        "[VERSION]\nmajor 1\nminor 4\nrevision 1\n[DEFINITIONS]\nAdcRasterTime 1e-7\n\
         BlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n\
         [BLOCKS]\n1 100 1 1 0 0 0 0\n2 200 0 0 0 2 1 0\n[RF]\n1 250 1 0 0 100 5 0.5\n\
         [GRADIENTS]\n1 1000 2 0 0\n[TRAP]\n2 1000 100 500 100 0\n[ADC]\n1 4 10000 0 3 0.2\n\
         [SHAPES]\nshape_id 1\nnum_samples 4\n0.5\n1\n1\n0.5\nshape_id 2\nnum_samples 3\n0.5\n1\n0.4\n"
            .into(),
    ));
    for (what, text) in texts {
        let before = seq::parse(&text, 7.0).unwrap_or_else(|e| panic!("{what}: {}", e.message));
        let (project, _) = import(&text, 7.0).unwrap_or_else(|e| panic!("{what}: {}", e.message));
        // By way of the browser.
        let project: Project =
            serde_json::from_str(&serde_json::to_string(&project).unwrap()).unwrap();
        let (c, after, _) = made(&project);
        assert!(c.warnings.is_empty(), "{what}: {:?}", c.warnings);
        same(&before, &after, &what);
    }
}

#[test]
fn a_flip_angle_is_the_net_area_of_the_pulse() {
    for (shape, extra) in [
        ("block", json!({})),
        ("sinc", json!({"tbw": 6, "window": 0.5})),
        ("gauss", json!({"tbw": 3})),
        ("formula", json!({"amplitude": "cos(pi*x/2)", "phase_curve": "30*x"})),
    ] {
        for duration in [0.35, 2.0, 2.003] {
            let mut p = template("se");
            let mut rf = json!({"shape": shape, "flip": 70, "duration": duration, "use": "e"});
            rf.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            p.items =
                vec![serde_json::from_value(json!({"type": "block", "id": 1, "rf": rf})).unwrap()];
            let (_, s, _) = made(&p);
            let e = &s.rf[0];
            let (x, y) = e.rf.b1.iter().fold((0.0, 0.0), |(x, y), b| (x + b.0, y + b.1));
            let flip = f64::hypot(x, y) * e.rf.dt * vlab_core::GAMMA_HZ_PER_T * 360.0;
            assert!((flip - 70.0).abs() < 1e-5, "{shape} {duration}: {flip}");
            assert!((e.rf.duration() - duration * 1e-3).abs() < 1e-12);
        }
    }
}

#[test]
fn mistakes_name_their_place_and_nothing_panics() {
    let base = serde_json::to_value(template("gre")).unwrap();
    let problem = |change: &dyn Fn(&mut Value)| {
        let mut p = base.clone();
        change(&mut p);
        post(api::compile, &json!({"project": p}))["problem"].clone()
    };
    let block = |p: &mut Value, i: usize, path: &str, v: Value| {
        *p["items"][0]["items"][i].pointer_mut(path).expect(path) = v;
    };
    let excite = base["items"][0]["items"][0]["id"].clone();
    let p = problem(&|p| block(p, 0, "/rf/flip", json!("flap")));
    assert_eq!((&p["node"], &p["field"]), (&excite, &json!("rf.flip")));
    assert!(p["message"].as_str().unwrap().contains("flap"));
    // A block may not be shorter than its events.
    let p = problem(&|p| p["items"][0]["items"][0]["duration"] = json!(1));
    assert_eq!((&p["node"], &p["field"]), (&excite, &json!("duration")));
    // An echo time too short for the gradients asks for a negative wait.
    let p = problem(&|p| p["params"][5]["value"] = json!(2));
    assert_eq!(p["field"], "duration", "{p}");

    for (what, change) in [
        ("endless", &(|p: &mut Value| p["items"][0]["count"] = json!(1e9)) as &dyn Fn(&mut Value)),
        ("too many", &|p| p["items"][0]["count"] = json!(100_000)),
        ("negative count", &|p| p["items"][0]["count"] = json!(-1)),
        ("empty", &|p| p["items"] = json!([])),
        ("counter shadows a parameter", &|p| p["items"][0]["var"] = json!("te")),
        ("reserved name", &|p| p["params"][0]["name"] = json!("pi")),
        ("zero field of view", &|p| p["fov_mm"][0] = json!(0)),
        ("fraction of a voxel", &|p| p["matrix"][0] = json!(10.5)),
        ("no ramps", &|p| p["items"][0]["items"][0]["gz"]["rise"] = json!(0)),
        ("bad raster", &|p| {
            p["raster"] = json!({"rf": 0, "gradient": 1e-5, "block": 1e-5, "adc": 1e-7})
        }),
        ("unknown use", &|p| p["items"][0]["items"][0]["rf"]["use"] = json!("x\n[SHAPES]")),
        ("unknown wave", &|p| {
            p["items"][0]["items"][1]["gx"] = json!({"shape": "imported", "amplitude_hz_per_m": 1,
                "first_hz_per_m": 0, "last_hz_per_m": 0, "waveform": 9, "time": -5, "delay_us": 0});
        }),
    ] {
        assert!(problem(change).is_object(), "{what} was accepted");
    }
    // A misspelt field would silently do nothing.
    let mut p = base.clone();
    p["items"][0]["items"][0]["rf"]["dely"] = json!(100);
    let e = api::compile(json!({"project": p}).to_string().as_bytes()).unwrap_err();
    assert!(e.message.contains("dely"), "{}", e.message);
}

#[test]
fn times_off_the_raster_move_with_a_warning() {
    let mut p = template("se");
    p.items = vec![
        serde_json::from_value::<Node>(json!({"type": "block", "id": 4, "gx":
            {"shape": "trapezoid", "amplitude": 5, "rise": 203, "flat": 500, "fall": 200}}))
        .unwrap(),
    ];
    let (c, s, _) = made(&p);
    assert_eq!(c.warnings.len(), 1);
    assert_eq!((c.warnings[0].node, c.warnings[0].field.as_str()), (Some(4), "gx.rise"));
    assert!((s.gradients[0][1].0 - 200e-6).abs() < 1e-12);
    assert!((s.gradients[0][1].1 - 5e-3).abs() < 1e-11);
}
