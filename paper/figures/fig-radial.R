# Two radial scans, measured and simulated. data/radial_*.csv are written by
# tools/extract_data.py from the comparison with two radial scans.
keys <- c("Measured", "Simulated")
spokes <- function(kind, title) {
  ggplot(read_data(sprintf("radial_%s.csv", kind)), aes(spoke)) +
    geom_line(aes(y = simulated, colour = keys[2]), linewidth = 0.5) +
    geom_point(aes(y = measured, colour = keys[1]), size = 0.6) +
    scale_colour_manual(values = set_names(c(ink, col_vlab), keys), limits = keys) +
    guides(colour = guide_legend(override.aes = list(shape = c(16, NA), linetype = c(0, 1)))) +
    scale_x_continuous(breaks = seq(0, 200, 40), expand = expansion(0.01)) +
    scale_y_continuous(limits = c(0.7, 1.02), breaks = seq(0.7, 1, 0.1)) +
    labs(title = title, x = "Spoke", y = "Signal")
}
p <- spokes("golden", panel("A", "Golden angles, used for the fit")) /
  spokes("uniform", panel("B", "Uniform angles, predicted")) +
  plot_layout(guides = "collect")
save_figure(p, "radial", 102)
