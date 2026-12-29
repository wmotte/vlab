# Largest difference with BMCTool per saturation sequence and tissue.
# data/cest.csv is written by tools/extract_data.py.
tissues <- c("White matter, 7 pools", "White matter, 2\u20134 pools", "White matter, super-Lorentzian",
             "Grey matter, 11 pools", "Creatine solution")
d <- read_data("cest.csv") |>
  count(row, name = "n") |>
  mutate(label = sprintf("%s (*n* = %d)", tissues[row + 1], n)) |>
  inner_join(read_data("cest.csv"), by = "row")
stopifnot(nrow(d) == 51)
p <- ggplot(d, aes(difference, fct_reorder(label, -row))) +
  geom_vline(xintercept = 1e-3, colour = "gray55", linewidth = 0.4, linetype = 2) +
  geom_point(colour = col_vlab, size = 1.7, alpha = 0.6, stroke = 0,
             position = position_jitter(width = 0, height = 0.2, seed = 1)) +
  scale_x_log10(breaks = 10^seq(-12, -2, 2), limits = c(5e-13, 1e-2),
                labels = \(x) sprintf("10<sup>\u2212%d</sup>", -round(log10(x)))) +
  rich(8e-4, 5.5, "10<sup>\u22123</sup> = 0.1%", hjust = 1, colour = quiet) +
  labs(x = "Largest difference (fraction of equilibrium)", y = NULL) +
  coord_cartesian(clip = "off") + theme_rows() +
  theme(axis.text.x = element_markdown(), panel.grid.major.y = element_line(colour = "gray92", linewidth = 0.4),
        plot.margin = margin(9, 5, 3, 3))
save_figure(p, "cest", 64, 130)
