# Three richer tissue models beside the measurements. data/tissue_*.csv are
# written by tools/extract_data.py.
lines <- c(lorentz = "Lorentzian line", super = "Super-Lorentzian line")
keys <- c("Measured", unname(lines), "Predicted (panel C)")
colours <- set_names(c(ink, col_alt, col_vlab, col_vlab), keys)
places <- c("London\n0.55\u20130.95", "Lund\n0.56\u20130.96", "Lund\n1.04\u20131.34")
rise <- read_data("tissue_rise.csv")
spans <- rise |>
  select(-measured) |>
  pivot_longer(-x, names_to = c("line", ".value"), names_sep = "_") |>
  mutate(x = x + if_else(line == "lorentz", -0.16, 0.16), line = lines[line])
a <- ggplot(spans) +
  geom_hline(yintercept = 0, colour = "gray50", linewidth = 0.4, linetype = 2) +
  geom_linerange(aes(x, ymin = low, ymax = high, colour = line), linewidth = 2.6, key_glyph = "path") +
  geom_point(data = rise, aes(x, measured, colour = keys[1]), size = 2, show.legend = TRUE) +
  scale_colour_manual(values = colours, limits = keys) +
  guides(colour = guide_legend(override.aes = list(shape = c(16, NA, NA, 18), linetype = c(0, 1, 1, 0),
                                                          linewidth = c(0, 1, 1, 0), size = c(2, 2, 2, 2.8)))) +
  scale_x_continuous(breaks = 0:2, labels = places, limits = c(-0.5, 2.5)) +
  scale_y_continuous(breaks = seq(0, 500, 100)) +
  labs(title = panel("A", "Rise with the field"), x = "Relative transmit field", y = "Change in signal (points)")

angle <- read_data("tissue_angle.csv") |>
  pivot_longer(-angle, names_to = "line", values_to = "asymmetry") |>
  mutate(line = lines[line])
b <- ggplot(angle, aes(angle, asymmetry)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 8.83, ymax = 21.33, fill = "gray90") +
  geom_hline(yintercept = 13.95, colour = ink, linewidth = 0.6) +
  note(3, 15.1, "Measured", hjust = 0, colour = ink) +
  geom_line(aes(colour = line), linewidth = 0.8) +
  scale_colour_manual(values = colours, guide = "none") +
  scale_x_continuous(breaks = seq(0, 90, 30), labels = degrees, expand = expansion(0)) +
  scale_y_continuous(breaks = seq(0, 25, 5), labels = degrees, limits = c(0, 25), expand = expansion(0)) +
  labs(title = panel("B", "Balanced echo"), x = "Fibre to main field", y = "Asymmetry")

models <- c("Measured", "Published values", "with noise floor", "with cell bodies", "with both")
fall <- read_data("tissue_fall.csv") |> mutate(model = factor(models, levels = rev(models)))
c <- ggplot(fall, aes(fall, model)) +
  geom_vline(xintercept = fall$fall[1], colour = "gray70", linewidth = 0.4, linetype = 2) +
  geom_segment(aes(x = 0, xend = fall, yend = model), colour = faint, linewidth = 0.9) +
  geom_point(aes(colour = y == 0, shape = y == 0, size = y == 0)) +
  scale_colour_manual(values = c(`TRUE` = ink, `FALSE` = col_vlab), guide = "none") +
  scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 18), guide = "none") +
  scale_size_manual(values = c(`TRUE` = 2, `FALSE` = 2.8), guide = "none") +
  scale_x_continuous(breaks = c(0, 4, 8), limits = c(0, 9), expand = expansion(0)) +
  labs(title = panel("C", "Late fall in diffusion signal"), x = "Fall (\u00d710<sup>\u22123</sup>)", y = NULL) +
  theme_rows()
p <- (a | b | c) + plot_layout(widths = c(1.25, 1, 0.9), guides = "collect")
save_figure(p, "tissue", 72)
