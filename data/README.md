# Data

Each row of each table, and each file of scanner parameters, indicates its origin. Values labelled `assumption` or `assumed` have been assumed, rather than measured.

| File | Contents | Origin |
|---|---|---|
| `brain_7t.csv` | Tissue of the human brain at 7T, for `vlab signal` and `vlab pdg` | Literature, DOI per row |
| `brain_3t.csv` | The same at 3T | Literature, DOI per row |
| `compartments.csv` | Presets for `vlab compartment` | Literature, DOI per row |
| `living_tissue.csv` | Fibre direction, breathing and other effects in a living head | Literature, DOI per row |
| `rat_7t_invivo.csv`, `rat_7t_exvivo.csv` | Tissue of the rat brain at 7T | Literature and assumptions, per row |
| `tissue_schema.csv` | Units and limits that a tissue table must meet | This project |
| `rat_brain_slice.json` | One coronal slice of the rat brain | [Waxholm Space atlas](https://doi.org/10.1016/j.neuroimage.2014.04.001), CC BY 4.0, resampled |
| `gradients_*.json`, `coil_*.json` | Example gradient systems and transmit coils | Published values and assumptions, per file |
| `field_model_synthetic.json` | Invented ring of eight transmit channels | This project |

`hardware/` holds more example systems:

| File | Contents |
|---|---|
| `girf_wuerzburg_7t.json` | Measured gradient response of a 7T scanner in Würzburg, from [Fast_GIRF](https://github.com/expRad/Fast_GIRF) (MIT license, [Scholten 2023](https://doi.org/10.1002/mrm.29523)) |
| `girf_*_assumed.json` | Assumed gradient responses |
| `gradients_3t_clinical.json`, `bruker_*.json` | Clinical 3T and preclinical 7T gradients |
| `pns_*.json` | Models of nerve stimulation |
| `coil_*.json` | Transmit coils with their heating factors |
| `vops_7t_head_8ch_em.json` | Matrices for local heating, calculated for a uniform sphere |
| `head_insert_nonlinear_assumed.json` | Assumed nonlinear field of a head gradient |

The various files are intended only as examples for calculation, and should not be taken as the specification of your own scanner.
