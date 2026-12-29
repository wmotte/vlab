# Seven common sequences in several programs, one column per program.
# data/ordinary_*.csv are written by tools/extract_data.py from
# results/comparisons/ordinary. Colours as in fig-comparison.
sequences <- c("Spoiled gradient echo", "Balanced SSFP", "Spin echo", "Turbo spin echo",
               "Stimulated echo", "Echo planar", "MP2RAGE")
runs <- tribble(
  ~key,           ~run,
  "own",          "vlab",
  "jemris",       "JEMRIS",
  "koma_fine",    "KomaMRI.jl<br><span style='color:#737373'>fine</span>",
  "koma_default", "KomaMRI.jl<br><span style='color:#737373'>default</span>",
  "mrz_best",     "MRzero<br><span style='color:#737373'>best setting</span>",
  "mrz_default",  "MRzero<br><span style='color:#737373'>default</span>")
gather_runs <- function(prefix, column) {
  runs |>
    mutate(data = map(key, \(k) read_data(paste0(prefix, k, ".csv")))) |>
    unnest(data) |>
    transmute(run = fct_inorder(mono(run)), y, value = .data[[column]]) |>
    drop_na()
}
outcomes <- c("Within 2%", "More than 2% off")
plot_runs <- function(data, title) {
  ggplot(data, aes(value, y)) +
    geom_hline(yintercept = 0:6, colour = faint, linewidth = 0.35) +
    facet_wrap(~run, nrow = 1) +
    coord_cartesian(clip = "off") +
    scale_y_reverse(breaks = 0:6, labels = sequences, expand = expansion(add = c(0.55, 1.15))) +
    labs(title = title, y = NULL) +
    theme_rows() +
    theme(strip.text = element_markdown(size = small, face = "plain", hjust = 0, vjust = 1, lineheight = 1.2,
                                          margin = margin(0, 0, 4, 0)),
          strip.clip = "off", panel.spacing.x = unit(4, "mm"))
}
errors <- gather_runs("ordinary_", "off") |>
  mutate(outcome = factor(outcomes[1 + (value > 0.02)], levels = outcomes))
first_run <- levels(errors$run)[1]
a <- plot_runs(errors, panel("A", "Accuracy")) +
  geom_vline(xintercept = 0.02, colour = "gray55", linewidth = 0.4, linetype = 2) +
  geom_text(data = tibble(run = factor(first_run, levels = levels(errors$run)), value = 0.032, y = -0.82),
            aes(value, y, label = "2%"), hjust = 0, vjust = 0.5, colour = "gray45",
            size = pt(small * 0.9), family = "Helvetica", inherit.aes = FALSE) +
  geom_point(aes(colour = outcome), size = 1.9) +
  scale_colour_manual(values = set_names(c(col_vlab, col_wrong), outcomes)) +
  scale_x_log10(breaks = 10^c(-4, -1), minor_breaks = 10^c(-5, -3, -2, 0), labels = percent,
                limits = c(7e-6, 20), expand = expansion(mult = c(0.08, 0.04))) +
  labs(x = "Largest error in the sequence")
times <- gather_runs("ordinary_time_", "s")
vlab_mean <- mean(times$value[as.integer(times$run) == 1])   # vlab is the first column
b <- plot_runs(times, panel("B", "Speed")) +
  geom_vline(xintercept = vlab_mean, colour = "gray55", linewidth = 0.4, linetype = 2) +
  geom_text(data = tibble(run = factor(first_run, levels = levels(times$run)), value = vlab_mean * 1.45, y = -0.82),
            aes(value, y, label = "60 ms"), hjust = 0, vjust = 0.5, colour = "gray45",
            size = pt(small * 0.9), family = "Helvetica", inherit.aes = FALSE) +
  geom_point(colour = "gray35", size = 1.9) +
  scale_x_log10(breaks = 10^c(-2, 1), minor_breaks = 10^c(-1, 0, 2), labels = c("10 ms", "10 s"),
                limits = c(3e-3, 400), expand = expansion(mult = c(0.08, 0.04))) +
  labs(x = "Computation time for one voxel") +
  theme(strip.text = element_blank())   # same columns as in A
save_figure(a / b, "ordinary", 112)
