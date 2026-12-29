# Figures of the paper

There is an R script corresponding to each figure in the directory `figures/`, and the numbers and images which they read are in `data/`. All require R 4.6, and the packages `tidyverse`, `patchwork`, `ggtext` and `png`.

```sh
cd paper
mkdir -p build/figures
Rscript --no-init-file tools/figures.R          # all figures
Rscript --no-init-file tools/figures.R spins    # one figure
```

The PDFs appear in `build/figures/`.

## Images from open data

The brain and phantom images `data/img-*.png` are all derived from published scans, as cited in the data availability statement of the paper. They have been masked, interpolated and scaled. Whatever license applies to the original data also applies to the images derived from them.
