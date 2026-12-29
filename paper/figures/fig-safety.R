# Screening of seven Pulseq files. data/safety_margins.csv is written by
# tools/extract_data.py from stored output of `vlab check` (data/check_*.json) with the
# conservative coil file.
limits <- c(gradient = "Gradient amplitude", b1_peak = "Peak *B*<sub>1</sub><sup>+</sup>",
            sar10 = "SAR, 10 s", sar360 = "SAR, 6 min")
files <- read_data("safety_margins.csv") |>
  mutate(label = str_replace(label, fixed("T2*"), "*T*<sub>2</sub>&#42;"))
d <- files |>
  pivot_longer(all_of(names(limits)), names_to = "limit", values_to = "ratio") |>
  mutate(limit = factor(limits[limit], levels = limits))
p <- ggplot(d, aes(ratio, i)) +
  annotate("rect", xmin = 1, xmax = 1.75, ymin = I(0), ymax = I(1), fill = "#FBEFE6") +
  geom_hline(yintercept = seq(0.5, 5.5), colour = "gray90", linewidth = 0.4) +
  geom_vline(xintercept = 1, colour = col_wrong, linewidth = 0.5) +
  geom_point(aes(y = i + (as.integer(limit) - 2.5) * 0.17, colour = limit, shape = limit, size = limit), stroke = 0.8) +
  note(1.72, -0.42, "Above the limit", hjust = 1, colour = col_wrong) +
  scale_colour_manual(values = set_names(c("gray55", col_alt, col_vlab, col_vlab), limits)) +
  scale_shape_manual(values = set_names(c(16, 16, 1, 16), limits)) +
  scale_size_manual(values = set_names(c(2.1, 2.1, 1.9, 2.1), limits)) +
  scale_y_reverse(breaks = files$i, labels = files$label, limits = c(6.5, -0.6), expand = expansion(0)) +
  scale_x_continuous(breaks = seq(0, 1.5, 0.5), labels = number, limits = c(0, 1.75), expand = expansion(0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Largest value in any window / design limit", y = NULL) +
  theme_rows() + theme(legend.location = "plot")
save_figure(p, "safety", 92, 130)
