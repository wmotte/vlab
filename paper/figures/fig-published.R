# Why published values of T1 differ. data/published_t1.csv is written by
# tools/extract_data.py from the comparison of published T1 methods, in the order of these labels.
rows <- tibble(
  y = c(0:8, 10:13, 15:26),
  study = c("Lu 2005", "Stikhov 2015", "Reynolds 2023, sinc", "Preibisch 2009", "Wright 2008",
            "Reynolds 2023, adiabatic", "Shin 2009", "Reynolds 2023, saturation", "Stanisz 2005",
            "Stikhov 2015, Look\u2013Locker", "Marques 2010, MP2RAGE", "Wright 2008, MPRAGE",
            "Shin 2009, Look\u2013Locker",
            "Teixeira 2019, 2.0 \u00b5T", "Teixeira 2019, 1.6 \u00b5T", "Teixeira 2019, 1.2 \u00b5T",
            "Teixeira 2019, 0.8 \u00b5T", "Teixeira 2019, 0.4 \u00b5T", "Preibisch 2009, 7.6 ms",
            "Preibisch 2009, 15.2 ms", "Preibisch 2009, 12.5 ms", "Preibisch 2009, 15.9 ms",
            "Chavez 2012", "Stikhov 2015", "Cheng 2006"))
groups <- c("Inversion or saturation recovery", "Inversion and a train of readouts",
            "Two or more flip angles")
d <- read_data("published_t1.csv") |>
  inner_join(rows, by = "y") |>
  mutate(group = factor(groups[findInterval(y, c(0, 10, 15))], levels = groups))
stopifnot(nrow(d) == 25)
keys <- c("Published", "Calculated, with bound protons", "Calculated, water only")

by_group <- facet_wrap(~group, ncol = 1, scales = "free_y", space = "free_y")
a <- ggplot(d, aes(y = y)) +
  geom_segment(aes(x = published, xend = calculated, yend = y), colour = "gray80", linewidth = 0.9) +
  geom_point(aes(x = water, colour = keys[3], shape = keys[3]), size = 2.2) +
  geom_point(aes(x = published, colour = keys[1], shape = keys[1]), size = 1.6) +
  geom_point(aes(x = calculated, colour = keys[2], shape = keys[2]), size = 2.4) +
  by_group +
  scale_colour_manual(values = set_names(c(ink, col_vlab, "gray60"), keys), limits = keys) +
  scale_shape_manual(values = set_names(c(16, 18, 124), keys), limits = keys) +
  scale_y_reverse(breaks = rows$y, labels = rows$study, expand = expansion(add = 0.6)) +
  scale_x_continuous(breaks = seq(0.6, 1.1, 0.1)) +
  labs(title = panel("A", "*T*<sub>1</sub> of white matter at 3T"), x = "*T*<sub>1</sub> (s)", y = NULL) +
  theme_rows() +
  theme(strip.text = element_markdown(hjust = 0, size = small, face = "bold"),
        legend.justification.bottom = c(0, 1))

stages <- c("Before the correction", "After the correction")
b <- ggplot(d, aes(y = y)) +
  geom_vline(xintercept = 0, colour = faint, linewidth = 0.5) +
  geom_point(aes(x = now, colour = stages[2], shape = stages[2]), size = 2) +
  geom_point(aes(x = before, colour = stages[1], shape = stages[1]), size = 2.9, stroke = 0.7) +
  by_group +
  scale_colour_manual(values = set_names(c(col_wrong, col_vlab), stages), limits = stages) +
  scale_shape_manual(values = set_names(c(1, 18), stages), limits = stages) +
  scale_y_reverse(breaks = NULL, expand = expansion(add = 0.6)) +
  scale_x_continuous(breaks = c(-30, 0, 30), limits = c(-42, 42), labels = \(x) paste0(number(x), "%")) +
  labs(title = panel("B", mono("vlab against an external programme", base)), x = "Difference in *T*<sub>1</sub>", y = NULL) +
  theme(axis.line.y = element_blank(), strip.text = element_markdown(colour = "white", size = small),
        legend.justification.bottom = c(0, 1))
p <- (a | b) + plot_layout(widths = c(1.35, 1)) &
  guides(colour = guide_legend(ncol = 1), shape = guide_legend(ncol = 1))
save_figure(p, "published", 142)
