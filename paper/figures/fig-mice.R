# A stronger saturation pulse in mice at 15.2T, measured and predicted.
# data/mice_*.csv are written by tools/extract_data.py from the comparison with mouse scans
# (measurements: Jin et al. 2026, CC BY 4.0). Ten scans of control mice.
d <- read_data("mice_spectrum.csv")
keys <- c("Measured", "Predicted")
offsets <- scale_x_log10(breaks = c(2, 5, 10, 20, 50))
a <- ggplot(d, aes(khz)) +
  geom_line(aes(y = predicted, colour = keys[2]), linewidth = 0.7) +
  geom_linerange(aes(ymin = low, ymax = high), colour = ink, linewidth = 0.4) +
  geom_point(aes(y = measured, colour = keys[1]), size = 1.7) +
  scale_colour_manual(values = set_names(c(ink, col_vlab), keys)) +
  guides(colour = guide_legend(override.aes = list(shape = c(16, NA), linetype = c(0, 1)))) +
  offsets + scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, 0.2)) +
  labs(title = panel("A", "Signal at 5 \u00b5T"), x = NULL, y = "Signal / unsaturated")
b <- ggplot(d, aes(khz, residual)) +
  geom_hline(yintercept = 0, colour = "gray70", linewidth = 0.4) +
  geom_linerange(aes(ymin = res_low, ymax = res_high), colour = col_vlab, linewidth = 0.4) +
  geom_line(colour = col_vlab, linewidth = 0.5) + geom_point(colour = col_vlab, size = 1.7) +
  offsets + scale_y_continuous(breaks = seq(-0.06, 0.02, 0.02), labels = number) +
  labs(title = panel("B", "Predicted minus measured"), x = "Frequency offset (kHz)", y = "Difference")
models <- c("Two pools,<br>super-Lorentzian", "Two pools,<br>Lorentzian", "Same signal<br>as at 3 \u00b5T", "Water only")
c <- ggplot(read_data("mice_errors.csv"), aes(error, y, colour = kind == 0)) +
  geom_vline(xintercept = 0.03, colour = col_wrong, linetype = 2, linewidth = 0.4) +
  geom_point(size = 1.5) +
  note(0.034, -0.48, "Limit set in advance", hjust = 0, colour = col_wrong) +
  scale_colour_manual(values = c(`TRUE` = col_vlab, `FALSE` = "gray50"), guide = "none") +
  scale_y_reverse(breaks = 0:3, labels = models, limits = c(3.4, -0.55), expand = expansion(0)) +
  scale_x_continuous(limits = c(0, 0.25), breaks = c(0, 0.1, 0.2), labels = number, expand = expansion(0)) +
  labs(title = panel("C", "Error in each scan"), x = "Mean absolute error", y = NULL) +
  theme_rows()
p <- ((a / b + plot_layout(heights = c(1.5, 1))) | c) + plot_layout(widths = c(1.1, 1), guides = "collect")
save_figure(p, "mice", 104)
