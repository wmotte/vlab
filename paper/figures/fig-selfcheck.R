# Errors with and without the dual-grid check. data/selfcheck_*.csv are written
# by tools/extract_data.py; the symbols of one column are spread sideways there.
d <- bind_rows(right = read_data("selfcheck_good.csv"), wrong = read_data("selfcheck_wrong.csv"),
               .id = "kind") |>
  mutate(way = round(x), part = if_else(way < 4, "a", "b"))
ways <- c("256", "1\u00a0024", "4\u00a0096", "16\u00a0384", "as many\nas needed", "limited\nmemory")
tally <- d |> group_by(way, part) |>
  summarise(wrong = sum(kind == "wrong"), none = 100 - n(), .groups = "drop")
stopifnot(identical(as.integer(tally$none), c(0L, 0L, 0L, 0L, 0L, 30L)))
side <- function(which, title) {
  ggplot(filter(d, part == which), aes(x, error)) +
    geom_hline(yintercept = 0.02, colour = "gray55", linewidth = 0.4, linetype = 2) +
    geom_point(aes(colour = kind), size = 1.3, alpha = 0.7, stroke = 0) +
    geom_text(data = filter(tally, part == which), aes(x = way, y = 25, label = paste(wrong, "wrong"),
              colour = if_else(wrong > 0, "wrong", "right")), fontface = "bold",
              size = pt(base), family = "Helvetica") +
    scale_colour_manual(values = c(right = col_vlab, wrong = col_wrong), guide = "none") +
    scale_x_continuous(breaks = 0:5, labels = ways, expand = expansion(add = 0.25)) +
    scale_y_log10(breaks = 10^(-5:0), labels = percent, limits = c(8e-6, 40)) +
    labs(title = title, x = "Number of spins", y = NULL) +
    theme(axis.ticks.x = element_blank())
}
a <- side("a", panel("A", "Fixed number of spins, no check")) +
  labs(y = "Largest error in the sequence")
b <- side("b", panel("B", "With the check")) +
  note(4.5, 0.028, "2%", vjust = 0) +
  note(5, 6, "30 declined") +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(), axis.line.y = element_blank(),
        panel.background = element_rect(fill = "#EEF5FA", colour = NA))
p <- (a | b) + plot_layout(widths = c(2, 1))
save_figure(p, "selfcheck", 84)
