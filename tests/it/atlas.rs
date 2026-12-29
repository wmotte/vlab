//! Sharing RF rotations across states must preserve recovery for every starting direction.
use std::path::Path;
use vlab::{
    mt::{REST, State, pack},
    pulse::Rf,
    tissue,
};

#[test]
fn shared_rotations_match_independent_pulses() {
    let tissues = tissue::load(Path::new("data/brain_7t.csv")).unwrap();
    let starts = [
        REST,
        State { water: [0.; 3], ..REST },
        State { water: [0.6, -0.8, 0.], bound: [0.12, 0.01, 0.45] },
        State { water: [-0.1, 0., -0.8], ..REST },
    ];
    for name in ["WM", "CSF"] {
        let pools = tissues[name].pools;
        for dt in [1e-6, 67e-6, 245e-6] {
            for b1 in [vec![(2e-6, -1e-6); 32], vec![(5e-6, 0.), (-3e-6, 1e-6), (0., 0.)]] {
                let rf = Rf { dt, b1 };
                let offset = -83.5;
                let scale = 0.73;
                let all = pools.pulse_states(starts, &rf, scale, offset);
                let alt = pools.prepare_super_lorentz_states(&rf, offset)(starts, scale);
                for (j, s) in starts.into_iter().enumerate() {
                    let one = pools.pulse_along(s, &rf, scale, |_| offset);
                    assert_eq!(pack(&all[j]), pack(&one));
                    let other = pools.pulse_super_lorentz(s, &rf, scale, offset);
                    assert_eq!(pack(&alt[j]), pack(&other));
                }
            }
        }
    }
}
