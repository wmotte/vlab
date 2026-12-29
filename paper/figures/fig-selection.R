# Computed by tools/compute_search.py (selection.csv): an illustration with
# normally distributed scores, not a result of the simulator. Not in the paper.
d <- read_data("selection.csv") |>
  pivot_longer(-n, names_to = "gain", values_to = "share", names_pattern = "s(\\d)")
p <- ggplot(d, aes(n, share, group = gain)) +
  geom_line(aes(alpha = gain), colour = col_vlab, linewidth = 0.8) +
  geom_text(data = slice_max(d, n, by = gain), aes(label = sprintf("Gain of %s SD", gain)), hjust = -0.08,
            size = pt(small), colour = ink, family = "Helvetica") +
  scale_alpha_manual(values = c(`1` = 0.4, `2` = 0.7, `3` = 1), guide = "none") +
  scale_x_log10(breaks = 10^(0:5), labels = number, expand = expansion(0)) +
  scale_y_continuous(breaks = seq(0, 100, 25), limits = c(0, 101), expand = expansion(0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Number of candidate sequences evaluated", y = "Winner affected by an error (%)") +
  theme(plot.margin = margin(4, 62, 3, 3))
save_figure(p, "selection", 68, 120)
