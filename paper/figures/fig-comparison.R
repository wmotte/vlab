# Outcome of 100 newly drawn sequences for this simulator and for the settings
# of KomaMRI, JEMRIS and MRzero. data/comparison.csv is written by
# tools/extract_data.py from results/comparisons/fair/table.json.
rows <- tribble(
  ~i, ~program,     ~setting,
  0,  "vlab",       "as many spins as needed",
  1,  "KomaMRI.jl", "fine, 16\u00a0384 even",
  2,  "KomaMRI.jl", "fine, 16\u00a0384 random",
  3,  "KomaMRI.jl", "default, 16\u00a0384 even",
  4,  "KomaMRI.jl", "default, 16\u00a0384 random",
  5,  "KomaMRI.jl", "default, 1\u00a0024 random",
  6,  "JEMRIS",     "16\u00a0384 even",
  7,  "JEMRIS",     "16\u00a0384 random",
  8,  "JEMRIS",     "1\u00a0024 random",
  9,  "MRzero",     "16 parts, 10\u00a0000 states",
  10, "MRzero",     "64 parts, 10\u00a0000 states",
  11, "MRzero",     "1 part, 1\u00a0000 states")
outcomes <- c(within = "Within 2%", wrong = "More than 2% off",
              none = "Out of memory or time")
counts <- read_data("comparison.csv")
stopifnot(all(counts$refused == 0))
d <- counts |>
  inner_join(rows, by = "i") |>
  pivot_longer(all_of(names(outcomes)), names_to = "outcome", values_to = "n") |>
  mutate(middle = cumsum(n) - n / 2, .by = i) |>       # of its own part of the bar
  mutate(outcome = factor(outcomes[outcome], levels = outcomes),
         program = fct_inorder(program), setting = fct_rev(fct_inorder(setting)))

p <- ggplot(d, aes(n, setting, fill = outcome)) +
  geom_col(position = position_stack(reverse = TRUE), width = 0.72, colour = "white", linewidth = 0.4) +
  geom_text(data = filter(d, n > 2), aes(x = middle, label = n, colour = outcome == outcomes[["within"]]),
            size = pt(small), fontface = "bold", family = "Helvetica", show.legend = FALSE) +
  geom_text(data = filter(d, n > 0, n <= 2, middle > 95), aes(x = 101.2, label = n),
            hjust = 0, colour = ink, size = pt(small), fontface = "bold", family = "Helvetica", show.legend = FALSE) +
  scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = ink)) +
  facet_grid(program ~ ., labeller = as_labeller(\(x) mono(x, base)), scales = "free_y", space = "free_y", switch = "y") +
  scale_fill_manual(values = set_names(c(col_vlab, "#EBA878", "gray85"), outcomes)) +
  scale_x_continuous(expand = expansion(c(0, 0.04)), breaks = seq(0, 100, 25)) +
  coord_cartesian(clip = "off") +
  labs(x = "Sequences (of 100)", y = NULL) +
  theme_rows() +
  theme(legend.location = "plot", strip.placement = "outside", strip.text.y.left = element_markdown(angle = 0, hjust = 0, vjust = 1,
          size = base, face = "bold", margin = margin(t = 4, r = 8)),
        panel.spacing.y = unit(3, "mm"))
save_figure(p, "comparison", 92)
