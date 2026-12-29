# What each layer of checks can reveal: a qualitative summary of the text.
# Nothing is computed.
checks <- c("Second grid", "Phase check of\nthe gradients", "Second\nsimulator", "Measurement")
faults <- c("A gradient rephases one grid", "A gradient rephases both grids",
            "A sign or time is wrong in the solver", "Both programmes simplify the tissue alike")
keys <- c("Can reveal the error", "Blind to it")
d <- expand_grid(fault = 1:4, check = 1:4) |>
  mutate(key = keys[c(1, 1, 1, 1,  2, 1, 1, 1,  2, 2, 1, 1,  2, 2, 2, 1) |> as.integer()])
p <- ggplot(d, aes(check, fault)) +
  annotate("segment", x = I(-0.51), xend = I(1), y = seq(0.5, 4.5), yend = seq(0.5, 4.5), colour = "gray88",
           linewidth = 0.4) +
  coord_cartesian(clip = "off") +
  geom_point(aes(fill = key, colour = key), shape = 21, size = 4, stroke = 0.7) +
  scale_fill_manual(values = set_names(c(col_vlab, "white"), keys), limits = keys) +
  scale_colour_manual(values = set_names(c(col_vlab, "gray55"), keys), limits = keys) +
  scale_x_continuous(breaks = 1:4, labels = checks, position = "top", limits = c(0.5, 4.5)) +
  scale_y_reverse(breaks = 1:4, labels = faults, expand = expansion(0)) +
  labs(x = NULL, y = NULL) +
  theme_rows() +
  theme(axis.text.y = element_markdown(size = base, colour = ink, hjust = 0),
        axis.text.x.top = element_text(size = base, colour = ink, vjust = 0, margin = margin(b = 5)),
        axis.line.x = element_blank(), axis.ticks.x = element_blank())
save_figure(p, "nets", 62)
