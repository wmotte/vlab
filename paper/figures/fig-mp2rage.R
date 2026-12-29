# vlab on the 7T MP2RAGE reference sequence. data/mp2rage_b1.csv is written by
# tools/extract_data.py from stored output.
tissues <- c(WM = "White matter", GM = "Gray matter", CSF = "CSF")
# three shades of the colour of vlab
colours <- set_names(c("#003B5C", col_vlab, "#7FB9DA"), tissues)
d <- read_data("mp2rage_b1.csv") |>
  select(b1, ends_with("_uni"), ends_with("_diff")) |>
  pivot_longer(-b1, names_to = c("tissue", ".value"), names_sep = "_") |>
  mutate(tissue = factor(tissues[tissue], levels = tissues))
curves <- function(column, title, y) {
  ggplot(d, aes(b1, .data[[column]], colour = tissue, shape = tissue)) +
    geom_line(linewidth = 0.7) + geom_point(size = 1.6) +
    scale_colour_manual(values = colours) +
    scale_shape_manual(values = set_names(c(16, 15, 17), tissues)) +
    scale_x_continuous(breaks = seq(0.6, 1.2, 0.2)) +
    labs(title = title, x = "Relative *B*<sub>1</sub><sup>+</sup>", y = y)
}
a <- curves("uni", panel("A", "Uniform image"), "MP2RAGE value") +
  scale_y_continuous(breaks = seq(-5, 2) / 10, labels = number)
b <- curves("diff", panel("B", "Difference between the two runs"), "Largest relative difference") +
  annotate("segment", x = 0.6, xend = 1.2, y = 0.01, yend = 0.01, colour = col_wrong, linetype = 2,
           linewidth = 0.4) +
  note(1.2, 0.0125, "No answer above 1%", hjust = 1, vjust = 0, colour = col_wrong) +
  scale_y_log10(breaks = 10^(-4:-2), labels = percent, limits = c(5e-5, 0.018))
p <- (a | b) + plot_layout(guides = "collect")
save_figure(p, "mp2rage", 72)
