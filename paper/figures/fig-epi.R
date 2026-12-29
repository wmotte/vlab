# Ghosts in echo-planar imaging. Images and curves from tools/render_epi.py.
# Measurements: Scholten et al. (CC BY 4.0).
w <- 38.5
h <- image_height("epi-real", w)
views <- tribble(~key, ~title, "real", "Real scan", "virtual", "Virtual scan",
                 "standard", "Usual correction", "corrected", "vlab trajectory")
bars <- 9                          # room for the gray scales
top <- canvas(full_width, bars + h + 7)
for (i in 1:4) {
  x <- (i - 1) * (full_width - w) / 3
  top <- top + put_image(paste0("epi-", views$key[i]), x, bars, w) +
    put_bar(x + 6, 5, w - 12, map_gray, c("0", if (i < 3) "100%" else "40%")) +
    rich(x, bars + h + 3.5, panel(LETTERS[i], mono(views$title[i], base)), size = base, hjust = 0)
}
d <- read_data("epi_swing.csv")
paths <- c("Measured", "Simulated", "Requested")
e <- ggplot(d, aes(line)) +
  geom_line(aes(y = asked, colour = paths[3], linetype = paths[3]), linewidth = 0.6) +
  geom_line(aes(y = simulated, colour = paths[2], linetype = paths[2]), linewidth = 0.7) +
  geom_point(aes(y = measured, colour = paths[1]), size = 1.2) +
  scale_colour_manual(values = set_names(c(ink, col_vlab, col_alt), paths), limits = paths) +
  scale_linetype_manual(values = set_names(c("blank", "solid", "22"), paths), limits = paths) +
  guides(colour = guide_legend(override.aes = list(shape = c(16, NA, NA)))) +
  scale_x_continuous(breaks = c(1, 20, 40, 60, 80, 100), expand = expansion(0.015)) +
  scale_y_continuous(breaks = seq(-2.4, -1.8, 0.2), labels = \(x) str_replace(sprintf("%.1f", x), "-", "\u2212")) +
  labs(title = panel("E", "Shift between forward and backward lines"), x = "Line in the echo train",
       y = "Shift (steps)") +
  theme(legend.key.width = unit(7, "mm"))
p <- wrap_elements(full = top) / wrap_elements(full = e) +
  plot_layout(heights = unit(c(bars + h + 7, 60), "mm"))
save_figure(p, "epi", bars + h + 7 + 60 + 4)
