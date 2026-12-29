# Diffusion signal of the cortex, measured and predicted. data/walls_*.csv are
# written by tools/extract_data.py.
keys <- c("Measured", "Permeable walls", "Closed walls")
d <- map_dfr(c(1, 2.5, 5, 7.5, 10, 12.5),
             \(b) read_data(sprintf("walls_b%d.csv", as.integer(10 * b))) |> mutate(b = b)) |>
  # Relative to closed walls, so that every panel has the same scale
  mutate(across(c(measured, minus, plus, open), \(value) value / closed), closed = 1)
lines <- d |>
  pivot_longer(c(open, closed), names_to = "model", values_to = "signal") |>
  mutate(model = if_else(model == "open", keys[2], keys[3]))
one <- lines |> group_by(b, model) |> filter(n() == 1) |> ungroup()   # a dash for a single time
looks <- list(scale_colour_manual(values = set_names(c(ink, col_vlab, col_alt), keys), limits = keys))
by_weighting <- \(b) panel_name[as.character(b)]
panel_name <- set_names(paste("*b* =", unique(d$b)), unique(d$b))
a <- ggplot(lines, aes(time, signal, colour = model)) +
  geom_line(data = anti_join(lines, one, by = c("b", "model")), aes(linetype = model), linewidth = 0.6) +
  geom_segment(data = one, aes(x = time - 3, xend = time + 3, yend = signal), linewidth = 0.8) +
  geom_linerange(data = d, aes(time, y = NULL, ymin = measured - minus, ymax = measured + plus, colour = keys[1]),
                 linewidth = 0.4) +
  geom_point(data = d, aes(y = measured, colour = keys[1]), size = 1.5) +
  facet_wrap(~b, nrow = 2, labeller = as_labeller(by_weighting)) +
  looks +
  scale_linetype_manual(values = set_names(c("solid", "32"), keys[2:3]), guide = "none") +
  scale_x_continuous(breaks = c(12, 27, 45), limits = c(8, 49)) +
  scale_y_continuous(breaks = seq(0.6, 1, 0.1), labels = number, limits = c(0.55, 1.08), expand = expansion(0)) +
  labs(title = panel("A", "Signal of the cortex"), x = "Time between the gradients (ms)", y = "Signal / prediction with closed walls") +
  theme(strip.text = element_markdown(face = "plain", size = small))
pairs <- c("*b* = 2.5, 12\u201327 ms", "*b* = 2.5, 27\u201345 ms", "*b* = 5, 15\u201327 ms", "*b* = 5, 27\u201345 ms",
           "*b* = 7.5, 27\u201345 ms", "*b* = 10, 27\u201345 ms")
b <- ggplot(read_data("walls_falls.csv"), aes(y = y)) +
  geom_vline(aes(xintercept = 0, colour = keys[3]), linetype = "32", linewidth = 0.6, show.legend = FALSE) +
  geom_segment(aes(x = measured, xend = open, yend = y), colour = "gray80", linewidth = 0.9) +
  geom_point(aes(x = measured, colour = keys[1]), size = 2) +
  geom_point(aes(x = open, colour = keys[2]), size = 2.8, shape = 18) +
  looks + guides(colour = "none") +
  scale_y_reverse(breaks = 0:5, labels = pairs, expand = expansion(add = 0.5)) +
  scale_x_continuous(breaks = c(0, 5, 10), limits = c(-0.4, 14)) +
  labs(title = panel("B", "Fall between two times"), x = "Fall in signal (\u00d710<sup>\u22123</sup>)", y = NULL) +
  theme_rows()
a <- a + guides(colour = guide_legend(override.aes = list(shape = c(16, NA, NA), linetype = c("blank", "solid", "32"),
                                                          linewidth = 0.6)))
p <- (a | b) + plot_layout(guides = "collect", widths = c(1.9, 1)) & theme(legend.key.width = unit(7, "mm"))
save_figure(p, "walls", 96)
