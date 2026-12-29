#!/usr/bin/env Rscript
# Draw figures of the paper as vector PDFs at their final width.
#
#   Rscript --no-init-file tools/figures.R             # all figures
#   Rscript --no-init-file tools/figures.R spins loop  # these figures
#
# Run from the root of the paper. tools/build.py calls it for the figures whose
# script or data changed.
options(warn = 1)
source(file.path("figures", "theme.R"))
wanted <- commandArgs(trailingOnly = TRUE)
if (length(wanted) == 0) {
  wanted <- str_match(list.files("figures", "^fig-.*[.]R$"), "^fig-(.*)[.]R$")[, 2]
}
for (name in wanted) {
  if (name == "_upright") {   # test image for tools/build.py: red above blue
    save_figure(canvas(20, 20) + put_raster(matrix(rep(c("#FF0000", "#0000FF"), each = 20)), 0, 0, 20, 20),
                name, 20, 20)
    next
  }
  source(file.path("figures", paste0("fig-", name, ".R")), local = new.env())
}
