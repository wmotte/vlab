# Balanced gradient echo with phase steps at 7T. Images and numbers from
# tools/render_bssfp.py. Measurement: Acikgoz et al. (CC BY 4.0).
views <- c(step0 = "Step 0\u00b0", step6 = "Step 120\u00b0", step12 = "Step 240\u00b0", asymmetry = "Asymmetry")
w <- 37; step <- (full_width - w) / 3
h <- image_height("bssfp-step0", w)
bars <- 9
top <- canvas(full_width, bars + h + 7)
for (i in 1:4) {
  x <- (i - 1) * step
  top <- top + put_image(paste0("bssfp-", names(views)[i]), x, bars, w, if (i == 4) map_diff) +
    rich(x, bars + h + 4, panel(LETTERS[i], views[i]), size = base, hjust = 0)
}
top <- top + put_bar(3 * step + 5, 4.5, w - 10, map_diff, c("\u221230\u00b0", "0", "30\u00b0"))

keys <- c("Measured", "Predicted", "Predicted, one kind of water")
looks <- list(
  scale_colour_manual(values = set_names(c(ink, col_vlab, col_alt), keys), limits = keys),
  scale_shape_manual(values = set_names(c(16, 18, 1), keys), limits = keys),
  scale_size_manual(values = set_names(c(1.9, 2.7, 1.9), keys), limits = keys))
modes <- read_data("bssfp_modes.csv") |>
  pivot_longer(-c(x, mode)) |>
  mutate(tissue = str_extract(name, "white|grey"),
         key = keys[case_when(str_detect(name, "predicted") ~ 2, str_detect(name, "one") ~ 3, TRUE ~ 1)],
         at = x + c(-0.22, 0, 0.22)[match(key, keys)])
strength <- function(which, title) {
  ggplot(filter(modes, tissue == which), aes(at, value, colour = key, shape = key, size = key)) +
    geom_point(stroke = 0.8, show.legend = TRUE) + looks +
    scale_x_continuous(breaks = 0:3, labels = c("\u22122", "\u22121", "1", "2"), limits = c(-0.4, 3.4)) +
    scale_y_continuous(breaks = seq(0, 1, 0.2), limits = c(0, 1)) +
    labs(title = title, x = "Fourier component", y = "Relative strength")
}
e <- strength("white", panel("E", "White matter"))
f <- strength("grey", panel("F", "Gray matter")) + labs(y = NULL)
turn <- read_data("bssfp_asymmetry.csv")
g <- ggplot(turn, aes(y)) +
  geom_hline(yintercept = 0, colour = "gray70", linewidth = 0.4) +
  geom_linerange(aes(x = y - 0.15, ymin = measured - less, ymax = measured + more), colour = ink, linewidth = 0.5) +
  geom_point(aes(x = y - 0.15, y = measured, colour = keys[1], shape = keys[1], size = keys[1])) +
  geom_point(data = drop_na(turn, predicted),
             aes(y = predicted, colour = keys[2], shape = keys[2], size = keys[2])) +
  geom_point(aes(x = y + 0.15, y = one, colour = keys[3], shape = keys[3], size = keys[3]), stroke = 0.8) +
  looks + guides(colour = "none", shape = "none", size = "none") +
  scale_x_continuous(breaks = 0:1, labels = c("White\nmatter", "Gray\nmatter"), limits = c(-0.5, 1.5)) +
  scale_y_continuous(breaks = seq(0, 20, 5), labels = degrees) +
  labs(title = panel("G", "Asymmetry"), x = NULL, y = NULL)
low <- (e | f | g) + plot_layout(guides = "collect", widths = c(1, 1, 0.8)) & theme(legend.position = "bottom")
p <- wrap_elements(full = top) / wrap_elements(full = low) + plot_layout(heights = unit(c(bars + h + 7, 66), "mm"))
save_figure(p, "bssfp", bars + h + 7 + 66 + 4)
