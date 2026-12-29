# Spoilers that a grid cannot see. data/lattice_*.csv are computed by
# tools/compute_search.py; whole cycles along x and y, -13 along z.
grids <- c("Grid 1 back in phase", "Grid 2 back in phase")
d <- bind_rows(read_data("lattice_first.csv") |> mutate(grid = grids[1]),
               read_data("lattice_second.csv") |> mutate(grid = grids[2]))
both <- read_data("lattice_both.csv")
p <- ggplot(d, aes(kx, ky)) +
  geom_point(data = both, shape = 0, size = 5.5, stroke = 0.8, colour = col_wrong) +
  geom_point(aes(colour = grid, shape = grid, size = grid), stroke = 0.8) +
  note(both$kx, both$ky - 8, "Both grids, at (67, 30, \u221213)", colour = col_wrong) +
  scale_colour_manual(values = set_names(c(col_vlab, col_alt), grids)) +
  scale_shape_manual(values = set_names(c(16, 1), grids)) +
  scale_size_manual(values = set_names(c(1.6, 2.3), grids)) +
  scale_x_continuous(breaks = seq(0, 100, 25)) + scale_y_continuous(breaks = seq(0, 100, 25)) +
  coord_equal(xlim = c(-1, 101), ylim = c(-1, 101), clip = "off") +
  labs(x = "Spoiler cycles along *x*", y = "Spoiler cycles along *y*")
save_figure(p, "lattice", 92, 92)
