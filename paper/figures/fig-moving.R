# Moving water. data/moving_*.csv are written by tools/extract_data.py from
# results/comparisons/ordinary and validation/mcmr.
keys <- c("vlab", "MRzero", "KomaMRI.jl", "MCMRSimulator")
colours <- set_names(c(col_program[c("vlab", "MRzero", "KomaMRI.jl")], "gray30"), keys)
looks <- list(
  scale_colour_manual(values = colours, limits = keys, labels = mono),
  scale_shape_manual(values = set_names(c(16, 2, 0, 1), keys), limits = keys, labels = mono),
  scale_size_manual(values = set_names(c(1.4, 2.8, 2.8, 2.8), keys), limits = keys, labels = mono))
versus_formula <- function(file, x, other) {
  d <- read_data(file)
  ggplot(d, aes(.data[[x]])) +
    geom_line(aes(y = formula), colour = "gray50", linewidth = 0.6) +
    geom_point(aes(y = .data[[other$column]]), colour = colours[[other$key]], size = 2.8, stroke = 0.7,
               shape = other$shape) +
    geom_point(aes(y = vlab), colour = col_vlab, size = 1.4)
}
a <- versus_formula("moving_diffusion.csv", "b_s_mm2", list(column = "MRzero", key = "MRzero", shape = 2)) +
  scale_x_continuous(breaks = c(0, 1000, 2000), labels = number) +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, 0.2)) +
  note(2150, 0.98, "Line: formula", hjust = 1) +
  labs(title = panel("A", "Free diffusion"), x = "*b* (s/mm<sup>2</sup>)", y = "Signal")
b <- versus_formula("moving_flow.csv", "speed_m_s", list(column = "KomaMRI", key = "KomaMRI.jl", shape = 0)) +
  scale_x_continuous(breaks = c(0, 0.25, 0.5), labels = \(x) map_chr(x, number)) + scale_y_continuous(labels = number) +
  note(0, -4.3, "Line: formula", hjust = 0) +
  labs(title = panel("B", "Flow"), x = "Speed (m/s)", y = "Phase (rad)")
walls <- bind_rows(cylinder = read_data("moving_cylinder.csv"), sphere = read_data("moving_sphere.csv"),
                   .id = "shape") |>
  pivot_longer(c(own, walk), names_to = "program", values_to = "signal") |>
  mutate(program = if_else(program == "own", "vlab", "MCMRSimulator"))
c <- ggplot(walls, aes(radius, signal)) +
  geom_line(data = filter(walls, program == "vlab"), aes(group = shape), colour = "gray80", linewidth = 0.5) +
  geom_point(data = filter(walls, program != "vlab"), aes(colour = program, shape = program, size = program),
             stroke = 0.7, show.legend = TRUE) +
  geom_point(data = filter(walls, program == "vlab"), aes(colour = program, shape = program, size = program)) +
  note(7.9, 0.86, "Spheres", hjust = 0) + note(8.6, 0.58, "Cylinders", hjust = 1) +
  looks +
  scale_x_continuous(limits = c(0, 11), breaks = c(0, 5, 10)) +
  scale_y_continuous(limits = c(0.4, 1.03), breaks = seq(0.4, 1, 0.1)) +
  labs(title = panel("C", "Diffusion inside walls"), x = "Radius (\u00b5m)", y = "Signal")
p <- (a | b | c) + plot_layout(guides = "collect")
save_figure(p, "moving", 68)
