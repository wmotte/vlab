# System phantom on four 0.55T scanners. data/keenan_*.csv are written by
# tools/extract_data.py from the published scans (Keenan et al. 2025).
runs <- tribble(
  ~key,      ~name,                       ~colour,            ~type,
  "observed", "Measured",                 ink,                "solid",
  "pairs",   "Repeat measurements",       "gray65",           "solid",
  "afi",     "Pulse with AFI",            col_vlab,           "solid",
  "ernst",   "Ernst formula with AFI",    okabe[["skyblue"]], "31",
  "slab",    "Pulse at slab position",    col_alt,            "solid",
  "nominal", "Nominal pulse",             col_alt,            "31")
looks <- list(scale_colour_manual(values = set_names(runs$colour, runs$name), limits = runs$name),
              scale_linetype_manual(values = set_names(runs$type, runs$name), limits = runs$name))
cdf <- runs |>
  filter(key != "observed") |>
  mutate(data = map(key, \(k) read_data(paste0("keenan_cdf_", k, ".csv")))) |>
  unnest(data)
a <- ggplot(cdf, aes(dist, pct, colour = name, linetype = name)) +
  geom_step(data = \(x) filter(x, key != "ernst"), linewidth = 0.8, show.legend = TRUE) +
  geom_step(data = \(x) filter(x, key == "ernst"), linewidth = 0.5) +
  looks +
  scale_x_continuous(breaks = seq(0, 40, 10), expand = expansion(c(0, 0.02))) +
  scale_y_continuous(breaks = seq(0, 100, 25), limits = c(0, 101), expand = expansion(0)) +
  labs(title = panel("A", "All 216 curves"), x = "Normalized shape distance",
       y = "Curves up to this distance (%)")
worst <- read_data("keenan_worst.csv")
fits <- worst |>
  select(angle, observed, afi, slab, nominal) |>
  pivot_longer(-angle, names_to = "key", values_to = "signal") |>
  inner_join(runs, by = "key") |>
  mutate(name = factor(name, levels = rev(runs$name)))
repeats <- worst |> select(angle, rep1, rep2) |> pivot_longer(-angle, values_to = "signal")
b <- ggplot(fits, aes(angle, signal)) +
  geom_line(data = repeats, aes(group = name), colour = "gray65", linewidth = 0.7) +
  geom_line(aes(colour = name, linetype = name), linewidth = 0.7, show.legend = FALSE) +
  geom_point(aes(colour = name), size = 1.6, show.legend = FALSE) +
  looks +
  scale_x_continuous(breaks = c(5.48, 9.65, 17.02, 30), labels = c("5.5", "9.7", "17", "30")) +
  scale_y_continuous(breaks = seq(0.2, 0.7, 0.1), limits = c(0.2, 0.72)) +
  labs(title = panel("B", "Largest miss, at the edge of the slab"), x = "Flip angle (\u00b0)",
       y = "Normalized signal")
p <- (a | b) + plot_layout(guides = "collect") &
  guides(colour = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2)) &
  theme(legend.key.width = unit(7, "mm"))
save_figure(p, "keenan", 84)
