# Every criterion recorded before the comparison with a scan. data/criteria.csv is kept by hand, one line per
# criterion. The three criteria that could not be judged stay in the file and are named in the caption.
d <- read_data("criteria.csv") |>
  filter(outcome != "not judged") |>
  mutate(mark = coalesce(c(`prerequisite missed` = "\u2020", `after correction` = "\u2021")[note], ""),
         label = str_replace_all(paste0(comparison, mark), "T([12])", "*T*<sub>\\1</sub>"), ratio = value / limit)
order <- d |> summarise(share = mean(outcome == "met"), n = n(), .by = c(group, label, field)) |>
  arrange(share, n)
d <- d |> mutate(group = fct_inorder(group), label = factor(label, order$label)) |>
  mutate(place = row_number(), .by = label)
looks <- c(met = "Met", missed = "Missed")
d <- d |> mutate(outcome = factor(looks[outcome], looks))
colours <- scale_colour_manual(values = set_names(c(col_vlab, col_wrong), looks), drop = FALSE)
shapes <- scale_shape_manual(values = set_names(c(16, 4), looks), drop = FALSE)
rows <- facet_grid(rows = vars(group), scales = "free_y", space = "free_y")
stripes <- theme(panel.grid.major.y = element_line(colour = "gray93", linewidth = 0.35), strip.text = element_blank(),
                 panel.spacing.y = unit(5, "mm"))
a <- ggplot(d, aes(place, label)) +
  geom_text(data = distinct(d, group, label, field), aes(x = -0.4, label = field), hjust = 0.5, size = pt(small),
            colour = quiet, family = "Helvetica") +
  geom_point(aes(colour = outcome, shape = outcome), size = 1.9, stroke = 0.8) +
  geom_text(data = distinct(d, group), aes(x = -Inf, y = Inf, label = group), hjust = 0, vjust = -0.6, size = pt(small),
            fontface = "bold", colour = ink, family = "Helvetica") +
  rows + colours + shapes + coord_cartesian(clip = "off") +
  scale_x_continuous(breaks = 1:5, limits = c(-1.4, 5.3)) +
  labs(title = panel("A", "All criteria"), x = "Criterion", y = NULL) + theme_rows() + stripes
b <- ggplot(d |> mutate(ratio = pmax(ratio, 1e-3)), aes(ratio, label)) +
  geom_blank() +
  geom_vline(xintercept = 1, colour = "gray40", linewidth = 0.4, linetype = 2) +
  geom_point(data = \(x) drop_na(x, ratio), aes(colour = outcome, shape = outcome), size = 1.9, stroke = 0.8) +
  rows + colours + shapes +
  scale_x_log10(breaks = 10^(-3:1), labels = c("0.001", "0.01", "0.1", "1", "10"), limits = c(8e-4, 25)) +
  labs(title = panel("B", "Errors with an upper limit"), x = "Error / limit", y = NULL) + theme_rows() + stripes +
  theme(axis.text.y = element_blank()) + guides(colour = "none", shape = "none")
p <- (a | b) + plot_layout(widths = c(1.15, 1), guides = "collect") & theme(legend.position = "bottom")
save_figure(p, "criteria", 178)
