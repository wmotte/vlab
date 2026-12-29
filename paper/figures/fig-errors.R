# Distribution of the errors for the 100 sequences of fig-comparison.
# data/errors_*.csv are written by tools/extract_data.py.
runs <- tribble(
  ~key,             ~i, ~name,                              ~colour,                     ~type,
  "own",            0,  "vlab",                             col_program[["vlab"]],       "solid",
  "jemris_even",    6,  "JEMRIS, 16\u00a0384 even",         col_program[["JEMRIS"]],     "62",
  "koma_fine_even", 1,  "KomaMRI.jl, fine, 16\u00a0384 even", col_program[["KomaMRI.jl"]], "solid",
  "mrz_16",         9,  "MRzero, 16 parts",                 col_program[["MRzero"]],     "6212",
  "koma_default",   5,  "KomaMRI.jl, default, 1\u00a0024 random", col_program[["KomaMRI.jl"]], "22") |>
  inner_join(read_data("comparison.csv") |> select(i, within), by = "i") |>
  mutate(label = fct_inorder(sprintf("%s (**%d**)", mono(name), within)))
d <- runs |>
  mutate(data = map(key, \(k) read_data(paste0("errors_", k, ".csv")))) |>
  unnest(data)
p <- ggplot(d, aes(off, count, colour = label, linetype = label)) +
  geom_vline(xintercept = 0.02, colour = "gray55", linewidth = 0.4, linetype = 2) +
  geom_step(linewidth = 0.8) +
  note(0.017, 5, "2%", hjust = 1) +
  scale_colour_manual(values = set_names(runs$colour, runs$label)) +
  scale_linetype_manual(values = set_names(runs$type, runs$label)) +
  scale_x_log10(breaks = 10^(-5:1), labels = percent, expand = expansion(c(0, 0.02))) +
  scale_y_continuous(breaks = seq(0, 100, 25), limits = c(0, 101), expand = expansion(0)) +
  labs(x = "Largest error in the sequence", y = "Sequences with a smaller error (of 100)") +
  guides(colour = guide_legend(title = "Sequences within 2%\nin bold", ncol = 2),
         linetype = guide_legend(title = "Sequences within 2%\nin bold", ncol = 2)) +
  theme(legend.title = element_text(size = small, colour = quiet), legend.key.width = unit(10, "mm"))
save_figure(p, "errors", 88)
