# Distribution of T1 in one slice, by two methods. data/protocol_t1.csv is
# written by tools/render_protocol.py.
methods <- c(mp2rage = "MP2RAGE", flash = "Two flip angles")
people <- c("Person 1", "Person 2")
d <- read_data("protocol_t1.csv") |>
  pivot_longer(-t1, names_to = c("method", "kind", "person"), names_pattern = "(mp2rage|flash)(measured|predicted)(\\d)",
               values_to = "share") |>
  filter(between(t1, 0.75, 2.88)) |>
  mutate(method = factor(methods[method], levels = methods), person = people[as.integer(person)])
side <- function(which, title) {
  ggplot(filter(d, kind == which), aes(t1, share, colour = method, linetype = person)) +
    geom_line(linewidth = 0.6) +
    scale_colour_manual(values = set_names(c("gray30", col_alt), methods)) +
    scale_linetype_manual(values = set_names(c("solid", "32"), people)) +
    scale_x_continuous(breaks = seq(1, 2.5, 0.5), expand = expansion(0)) +
    scale_y_continuous(breaks = seq(0, 25, 5), limits = c(0, 25), expand = expansion(0)) +
    labs(title = title, x = "*T*<sub>1</sub> (s)", y = "Voxels per 0.03 s (%)")
}
p <- (side("measured", panel("A", "Measured")) | side("predicted", panel("B", "Predicted")) + labs(y = NULL)) +
  plot_layout(guides = "collect")
save_figure(p, "t1methods", 72)
