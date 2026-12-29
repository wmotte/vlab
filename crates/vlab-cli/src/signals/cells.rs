//! Checked steady-state measurements for a calling program. The host scopes the directory to the
//! executable. Only the scheduler knows how many spins the middle field asked its neighbours
//! to start with, so the final lookup belongs here, after that field has been measured.

use super::*;
use std::{
    fs,
    io::{self, Read, Write},
};

/// Words of metadata before the samples. The length of a cell follows from it, so a cell with
/// another number of words is a miss.
const HEAD: usize = 5;

pub(super) struct Cache {
    dir: PathBuf,
    field: f64,
}

impl Cache {
    pub(super) fn for_table(a: &SignalArgs, sequence: &str) -> Option<Self> {
        // Extra echoes depend on the complete field grid. Fixed-spin estimates must never
        // supply a checked answer. Moving spins require cycles and are also excluded.
        if !a.partial
            || a.all_echoes
            || a.spins.is_some()
            || a.cycles.is_some()
            || a.raw
            || std::env::var_os("VFCD_NO_CACHE").is_some_and(|s| !s.is_empty())
        {
            return None;
        }
        let root = std::env::var_os("VFCD_SIGNAL_CELLS").filter(|s| !s.is_empty())?;
        Some(Self { dir: PathBuf::from(root).join(sequence), field: a.field })
    }

    pub(super) fn cell(&self, t: &tissue::Tissue, set: &signal::Settings) -> Cell {
        let mut h = Sha256::new();
        for word in tissue_key(t) {
            h.update(word.to_le_bytes());
        }
        for value in [self.field, set.b1, set.b0] {
            h.update(value.to_le_bytes());
        }
        // Zero (the middle field) and the initial grid both start at the bottom of the ladder.
        for value in [set.spins, set.from.max(set.spins), set.max_bytes, set.refine as usize] {
            h.update(value.to_le_bytes());
        }
        h.update([u8::from(set.resolve_frequencies), set.lineshape as u8, u8::from(set.lab_frame)]);
        Cell(self.dir.join(format!("{:x}", h.finalize())))
    }
}

pub(super) struct Cell(PathBuf);

impl Cell {
    fn path(&self, centres: bool) -> PathBuf {
        self.0.with_extension(if centres { "images" } else { "train" })
    }

    pub(super) fn load(&self, p: &signal::Program, centres: bool) -> Option<measure::Measured> {
        if centres && let Some(m) = self.read(p.images.len(), true) {
            return Some(m);
        }
        let mut m = self.read(p.readouts.len(), false)?;
        if centres {
            keep_centres(&mut m, p);
        }
        Some(m)
    }

    // Keep the exact floating-point bits. Five words of metadata precede the complex samples,
    // the differences between the two runs and, for full trains, the longitudinal samples. A checksum covers the key and payload.
    fn checksum(&self, centres: bool, payload: &[u8]) -> [u8; 32] {
        Sha256::new()
            .chain_update(self.0.as_os_str().as_encoded_bytes())
            .chain_update([centres as u8])
            .chain_update(payload)
            .finalize()
            .into()
    }

    fn read(&self, count: usize, centres: bool) -> Option<measure::Measured> {
        let size = 8 * (HEAD + count * if centres { 4 } else { 5 });
        let file = fs::File::open(self.path(centres)).ok()?;
        let mut bytes = Vec::new();
        file.take((size + 33) as u64).read_to_end(&mut bytes).ok()?;
        if bytes.len() != size + 32 || self.checksum(centres, &bytes[..size]) != bytes[size..] {
            return None;
        }
        let words = bytes[..size].as_chunks::<8>().0;
        let spins = usize::try_from(u64::from_le_bytes(words[0])).ok()?;
        let difference = f64::from_le_bytes(words[1]);
        let own_frequencies = u64::from_le_bytes(words[2]) != 0;
        let folded = u64::from_le_bytes(words[3]) != 0;
        let positions_per_frequency = usize::try_from(u64::from_le_bytes(words[4])).ok()?;
        if !(0.0..=measure::AGREEMENT).contains(&difference)
            || !spins.is_power_of_two()
            || positions_per_frequency == 0
        {
            return None;
        }
        let (xy, rest) = words[HEAD..].split_at(2 * count);
        let (gap, z) = rest.split_at(2 * count);
        let pairs = |words: &[[u8; 8]]| -> Vec<(f64, f64)> {
            let pair = |&[x, y]: &[[u8; 8]; 2]| (f64::from_le_bytes(x), f64::from_le_bytes(y));
            words.as_chunks::<2>().0.iter().map(pair).collect()
        };
        let transverse = pairs(xy);
        let longitudinal = z.iter().copied().map(f64::from_le_bytes).collect();
        Some(measure::Measured {
            signal: signal::Signal { transverse, longitudinal },
            spins,
            difference: Some(difference),
            own_frequencies,
            gap: Some(pairs(gap)),
            line: false,
            phase_histories: None,
            folded,
            positions_per_frequency,
        })
    }

    pub(super) fn save(&self, m: &measure::Measured, centres: bool) -> io::Result<()> {
        let (Some(difference), Some(gap)) = (m.difference, &m.gap) else { return Ok(()) };
        let mut bytes = Vec::new();
        bytes.extend((m.spins as u64).to_le_bytes());
        bytes.extend(difference.to_le_bytes());
        bytes.extend(u64::from(m.own_frequencies).to_le_bytes());
        bytes.extend(u64::from(m.folded).to_le_bytes());
        bytes.extend((m.positions_per_frequency as u64).to_le_bytes());
        for &(x, y) in m.signal.transverse.iter().chain(gap) {
            bytes.extend(x.to_le_bytes());
            bytes.extend(y.to_le_bytes());
        }
        for z in &m.signal.longitudinal {
            bytes.extend(z.to_le_bytes());
        }
        let dir = self.0.parent().expect("cell has a sequence directory");
        fs::create_dir_all(dir)?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        tmp.write_all(&bytes)?;
        tmp.write_all(&self.checksum(centres, &bytes))?;
        tmp.persist(self.path(centres))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_compatible_grids_share_a_cell() {
        let cache = Cache { dir: "sequence".into(), field: 7.0 };
        let t = tissue::Tissue::water(1.0, 1.0, 0.06, 0.04);
        let set = signal::Settings::default();
        let key = |set| cache.cell(&t, &set).0;
        assert_eq!(key(set), key(signal::Settings { from: set.spins, ..set }));
        for other in [
            signal::Settings { from: 65536, ..set },
            signal::Settings { refine: true, ..set },
            signal::Settings { max_bytes: set.max_bytes / 2, ..set },
            signal::Settings { b1: set.b1.next_up(), ..set },
            signal::Settings { b0: 1.0, ..set },
            signal::Settings { lineshape: vlab::mt::Lineshape::SuperLorentz, ..set },
        ] {
            assert_ne!(key(set), key(other));
        }
        let other = tissue::Tissue { t2star: t.t2star.next_up(), ..t };
        assert_ne!(key(set), cache.cell(&other, &set).0);
    }

    #[test]
    fn checked_cells_round_trip_and_corruption_is_a_miss() {
        let dir = tempfile::tempdir().unwrap();
        let cell = Cell(dir.path().join("one"));
        let mut m = measure::Measured {
            spins: 16384,
            own_frequencies: true,
            difference: None,
            gap: Some(vec![(1e-3, -0.0), (-2e-4, 3e-5)]),
            line: false,
            phase_histories: None,
            folded: true,
            positions_per_frequency: 16,
            signal: signal::Signal {
                transverse: vec![(1.0_f64.next_down(), -0.0), (0.25, -0.2)],
                longitudinal: vec![0.1, 0.15],
            },
        };
        cell.save(&m, false).unwrap();
        assert!(!cell.path(false).exists());
        m.difference = Some(0.001);
        cell.save(&m, false).unwrap();
        let got = cell.read(2, false).unwrap();
        assert_eq!(got.signal.transverse, m.signal.transverse);
        assert!(got.signal.transverse[0].1.is_sign_negative());
        assert_eq!(got.signal.longitudinal, m.signal.longitudinal);
        assert_eq!(got.spins, m.spins);
        assert_eq!(got.difference, m.difference);
        assert_eq!(got.gap, m.gap);
        assert!(got.own_frequencies && got.folded);
        assert_eq!(got.positions_per_frequency, m.positions_per_frequency);
        assert!(cell.read(1, false).is_none());
        let path = cell.path(false);
        let mut bytes = fs::read(&path).unwrap();
        bytes[24] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(cell.read(2, false).is_none());
        fs::write(&path, &bytes[..12]).unwrap();
        assert!(cell.read(2, false).is_none());
    }
}
