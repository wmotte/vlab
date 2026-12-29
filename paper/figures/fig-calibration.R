# Reported difference against the distance to the reference. data/calibration.csv
# is written by tools/extract_data.py: 1 072 sequences answered during development.
d <- read_data("calibration.csv")
ticks <- 10^(-5:-2)
p <- ggplot(d, aes(difference, off)) +
  annotate("segment", x = 1e-5, y = 1e-5, xend = 0.03, yend = 0.03, colour = "gray40", linewidth = 0.4) +
  annotate("segment", x = 1e-2, xend = 1e-2, y = 1e-5, yend = 0.04, colour = col_wrong, linewidth = 0.4, linetype = 2) +
  annotate("segment", x = 1e-5, xend = 0.03, y = 2e-2, yend = 2e-2, colour = "gray55", linewidth = 0.4, linetype = 2) +
  geom_point(colour = col_vlab, size = 0.9, alpha = 0.35, stroke = 0) +
  note(0.0112, 1.6e-5, "No answer\nbeyond 1%", hjust = 0, vjust = 0, colour = col_wrong) +
  note(1.1e-5, 2.5e-2, "2% from the reference", hjust = 0, vjust = 0) +
  note(3.3e-2, 3.5e-2, "Equal", hjust = 0) +
  scale_x_log10(breaks = ticks, labels = percent) + scale_y_log10(breaks = ticks, labels = percent) +
  coord_equal(xlim = c(9e-6, 0.04), ylim = c(9e-6, 0.04), clip = "off") +
  labs(x = "Difference between the two estimates", y = "Difference from the reference") +
  theme(plot.margin = margin(4, 30, 3, 3))
save_figure(p, "calibration", 88, 104)
