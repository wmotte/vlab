# Why T1 from two flip angles was long. data/t1_*.csv are written by
# tools/extract_data.py.
lines <- c(measured = "As published", second = "With the second field map", calculated = "Predicted")
d <- read_data("t1_field.csv") |>
  mutate(group = row_number()) |>
  pivot_longer(-group, names_to = c(".value", "person"), names_pattern = "(\\D+)(\\d)") |>
  pivot_longer(all_of(names(lines)), names_to = "series", values_to = "t1") |>
  mutate(series = factor(lines[series], levels = lines), person = paste("Person", person))
a <- ggplot(d, aes(field, t1, colour = series, linetype = person)) +
  geom_line(linewidth = 0.6) + geom_point(size = 1.5, show.legend = FALSE) +
  scale_colour_manual(values = set_names(c(ink, col_alt, col_vlab), lines), guide = "none") +
  scale_linetype_manual(values = c("Person 1" = "solid", "Person 2" = "32")) +
  note(0.86, c(1.72, 1.36, 1.03), lines, hjust = 0, colour = c(ink, "#B87A00", col_vlab)) +
  scale_x_continuous(breaks = seq(0.9, 1.3, 0.1)) +
  scale_y_continuous(breaks = seq(1, 2, 0.2), limits = c(1, 1.95)) +
  labs(title = panel("A", "Transmit field"), x = "Transmit field, first map", y = "*T*<sub>1</sub> of white matter (s)") +
  theme(legend.key.width = unit(7, "mm"), legend.justification = "center")
b <- ggplot(read_data("t1_spoiling.csv"), aes(step, error)) +
  geom_hline(yintercept = 0, colour = "gray70", linewidth = 0.4) +
  geom_hline(yintercept = 44.1, colour = col_wrong, linetype = 2, linewidth = 0.5) +
  geom_line(colour = col_vlab, linewidth = 0.6) +
  note(90, 38.5, "Needed to explain the measurement", colour = col_wrong) +
  note(90, 8, "Left by the spoiling", colour = col_vlab) +
  scale_x_continuous(breaks = seq(0, 180, 60), labels = degrees, expand = expansion(0.01)) +
  scale_y_continuous(breaks = seq(-20, 40, 10), labels = \(x) paste0(number(x), "%")) +
  labs(title = panel("B", "Spoiling"), x = "Phase step", y = "Error in *T*<sub>1</sub>")
p <- (a | b)
save_figure(p, "t1field", 76)
