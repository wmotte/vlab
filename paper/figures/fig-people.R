# Deep white matter against the transmit field. data/people_*.csv are written by
# tools/extract_data.py from the comparison with the CFMM-7T scans.
keys <- c("Measured", "Predicted, super-Lorentzian line", "Predicted, Lorentzian line")
colours <- scale_colour_manual(values = set_names(c(ink, col_vlab, col_alt), keys), breaks = keys)
lines <- scale_linetype_manual(values = set_names(c("solid", "solid", "22"), keys), breaks = keys)
shapes <- scale_shape_manual(values = set_names(c(16, 18, 5), keys), breaks = keys)
heads <- map_dfr(1:4, \(n) read_data(sprintf("people_head%d.csv", n)) |> mutate(head = paste("London", n)))
long <- function(data) {
  pivot_longer(data, c(measured, model, earlier), names_to = "key", values_to = "y") |>
    mutate(key = factor(keys[match(key, c("measured", "model", "earlier"))], keys))
}
band <- function(data) {
  ggplot(long(data), aes(b1, y, colour = key)) +
    geom_line(aes(linetype = key), linewidth = 0.6) +
    geom_point(data = \(d) filter(d, key == keys[1]), size = 1.5) +
    facet_wrap(~head, nrow = 1) + colours + lines +
    scale_x_continuous(breaks = c(0.55, 0.75, 0.95), limits = c(0.52, 0.98)) +
    labs(x = "Relative *B*<sub>1</sub><sup>+</sup>", y = NULL)
}
a <- band(heads)
a$layers <- c(geom_ribbon(data = heads, aes(b1, ymin = low, ymax = high, fill = "Range of 24 simulations"),
                          inherit.aes = FALSE, alpha = 0.18), a$layers)
a <- a + scale_y_continuous(breaks = seq(2200, 2600, 100), labels = number) +
  scale_fill_manual(values = col_vlab) +
  labs(y = "Uniform image (points)", title = panel("A", "Four people, different places")) +
  theme(panel.spacing.x = unit(5.5, "mm"))
b <- band(read_data("people_olsson.csv") |> mutate(head = "Lund")) +
  scale_y_continuous(breaks = seq(3400, 3600, 100), labels = number) +
  labs(title = panel("B", "One person"))
pairs <- read_data("people_pairs.csv") |>
  mutate(pair = factor(paste("London", pair), rev(paste("London", pair))))
c <- ggplot(long(pairs), aes(y, pair, colour = key, shape = key)) +
  geom_vline(xintercept = 0, colour = "gray55", linewidth = 0.4) +
  geom_point(size = 2.2, stroke = 0.7) + colours + shapes + guides(colour = "none", shape = "none") +
  scale_x_continuous(breaks = seq(0, 60, 20), limits = c(0, 66), labels = number) +
  labs(x = "Change of the left\u2013right difference (points)", y = NULL,
       title = panel("C", "Same mirrored places, compared between two people")) +
  theme_rows()
top <- (a | b) + plot_layout(widths = c(4.4, 1))
p <- (top / c) + plot_layout(heights = c(1.25, 1), guides = "collect") &
  theme(legend.position = "bottom", legend.box = "vertical")
save_figure(p, "people", 125)
