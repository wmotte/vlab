# Two spin grids under two spoilers. data/spins_*.csv are written by
# tools/extract_data.py from the lattice steps of the simulator (Grid 1: 1 024
# spins with steps 1, 19, 49; Grid 2: 1 021 spins with steps 1, 987, 555).
grids <- c("Grid 1 (1\u00a0024 spins)", "Grid 2 (1\u00a0021 spins)")
looks <- list(scale_colour_manual(values = set_names(c(col_vlab, col_alt), grids), limits = grids),
              scale_shape_manual(values = set_names(c(16, 1), grids), limits = grids))
points <- bind_rows(read_data("spins_points_second.csv") |> mutate(grid = grids[2]),
                    read_data("spins_points.csv") |> mutate(grid = grids[1])) |>
  filter(abs(x) <= 0.116, abs(y) <= 0.146)
# Lines of constant spoiler phase, 19x - y = m + 9/1024: every spin of Grid 1 is on one
phase <- expand_grid(m = -2:2, y = c(-0.15, 0.15)) |> mutate(x = (m + 9 / 1024 + y) / 19)

a <- ggplot(points, aes(x, y)) +
  geom_line(data = phase, aes(group = m), colour = "gray70", linewidth = 0.4) +
  geom_point(aes(colour = grid, shape = grid), size = 1.3, stroke = 0.6) +
  looks +
  scale_x_continuous(breaks = seq(-2, 2) / 20, labels = number) +
  scale_y_continuous(breaks = seq(-2, 2) / 20, labels = number) +
  coord_equal(xlim = c(-0.12, 0.12), ylim = c(-0.15, 0.15), expand = FALSE) +
  labs(title = panel("A", "Center of the voxel, spoiler (19, \u22121, 0)"),
       x = "*x* / voxel", y = "*y* / voxel")

coherence <- read_data("spins_coherence.csv")
rephased <- function(first, second) {
  bind_rows(coherence |> transmute(kx, length = .data[[first]], grid = grids[1]),
            coherence |> transmute(kx, length = .data[[second]], grid = grids[2])) |>
    drop_na()
}
stems <- function(data, title, text, text_x, hjust) {
  ggplot(data, aes(kx, length, colour = grid, shape = grid)) +
    geom_hline(yintercept = 0, colour = faint, linewidth = 0.4) +
    geom_point(data = tibble(kx = setdiff(0:100, data$kx[data$length > 0])), aes(kx, 0), inherit.aes = FALSE,
               size = 0.4, colour = "gray50") +
    geom_segment(data = filter(data, grid == grids[1]), aes(xend = kx, yend = 0),
                 linewidth = 0.7, show.legend = FALSE) +
    geom_point(aes(size = grid), stroke = 0.8, show.legend = FALSE) +
    rich(text_x, 0.62, text, hjust = hjust, colour = quiet) +
    looks +
    scale_size_manual(values = set_names(c(1.6, 2.8), grids), limits = grids) +
    scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 25)) +
    scale_y_continuous(limits = c(-0.06, 1.12), breaks = c(0, 0.5, 1), labels = number) +
    labs(title = title, x = NULL, y = "Coherence")
}
# Grid 2 at k = 19 is drawn at zero, so that the disagreement is visible
b <- rephased("a_first", "a_second") |>
  add_row(kx = 19, length = 0, grid = grids[2]) |>
  stems(panel("B", "Spoiler (*k*, \u22121, 0), caught by the second grid"),
        "At *k* = 19 only Grid 1<br>comes back into phase", 24, 0)
c <- rephased("b_first", "b_second") |>
  stems(panel("C", "Spoiler (*k*, 30, \u221213), caught by the analytic check"),
        "At *k* = 67 both grids<br>come back into phase", 62, 1) +
  labs(x = "Spoiler cycles along *x*, *k*")

p <- (a | (b / c)) + plot_layout(guides = "collect", widths = c(1, 1.45))
save_figure(p, "spins", 84)
