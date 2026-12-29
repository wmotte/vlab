# The rat brain, measured and simulated. Images and data/rat_regions.csv from
# tools/render_rat.py. Template, tissue maps and atlas: SIGMA (CC BY 4.0).
views <- c(measured = "Measured", simulated = "Simulated", difference = "Simulated \u2212 measured")
w <- c(sagittal = 45, axial = 25.2, coronal = 25.2)   # one scale
h <- set_names(map2_dbl(paste0("rat-", names(w), "-measured"), w, image_height), names(w))
gap <- 9
bars <- 9
high <- bars + h[["axial"]] + 1.5
height <- high + h[["sagittal"]] + 7
top <- canvas(full_width, height)
for (i in 1:3) {
  x <- (i - 1) * (w[["sagittal"]] + gap)
  map <- if (i == 3) map_diff
  image <- \(plane) sprintf("rat-%s-%s", plane, names(views)[i])
  top <- top +
    put_image(image("sagittal"), x, high, w[["sagittal"]], map) +
    put_image(image("axial"), x, bars, w[["axial"]], map) +
    put_image(image("coronal"), x + 26.6, bars + (h[["axial"]] - h[["coronal"]]) / 2, w[["coronal"]], map) +
    rich(x, height - 2.5, panel(LETTERS[i], views[i]), size = base, hjust = 0)
}
second <- w[["sagittal"]] + gap
top <- top +
  # the sagittal image is 28.7 mm wide: 764 pixels, four per template voxel of 0.15 mm
  annotate("segment", x = 31, xend = 31 + 5 * w[["sagittal"]] / 28.7, y = 13, linewidth = 0.8, colour = ink) +
  note(31 + 2.5 * w[["sagittal"]] / 28.7, 12, "5 mm", vjust = 1, colour = ink) +
  put_bar(second - 13, 4.5, 26, map_gray, c("0.6", "1.0", "1.4")) +
  put_bar(2 * second + 10, 4.5, 26, map_diff, c("\u22120.3", "0", "0.3"))

names_shown <- c("Isocortex", "Hippocampus", "Thalamus", "Hypothalamus", "Piriform", "Striatum", "White matter")
d <- read_data("rat_regions.csv") |> mutate(x = row_number())
keys <- c("Measured", "Simulated")
b <- ggplot(d, aes(x)) +
  geom_vline(xintercept = 5.5, colour = "gray55", linewidth = 0.4, linetype = 2) +
  geom_linerange(aes(x = x - 0.1, ymin = low, ymax = high), linewidth = 0.6, colour = ink) +
  geom_point(aes(x = x - 0.1, y = measured, colour = keys[1], shape = keys[1]), size = 2) +
  geom_point(aes(x = x + 0.1, y = predicted, colour = keys[2], shape = keys[2]), size = 2.8) +
  note(5.4, 0.825, "Relaxation times measured", hjust = 1) + note(5.6, 0.825, "Assumed", hjust = 0) +
  scale_colour_manual(values = set_names(c(ink, col_vlab), keys)) +
  scale_shape_manual(values = set_names(c(16, 18), keys)) +
  scale_x_continuous(breaks = 1:7, labels = names_shown, expand = expansion(add = 0.5)) +
  scale_y_continuous(breaks = seq(0.8, 1.05, 0.05), limits = c(0.8, 1.06)) +
  labs(title = panel("D", "Regions"), x = NULL, y = "Signal / isocortex") +
  theme(axis.ticks.x = element_blank())
p <- wrap_elements(full = top) / wrap_elements(full = b) + plot_layout(heights = unit(c(height, 56), "mm"))
save_figure(p, "rat", height + 56 + 4)
