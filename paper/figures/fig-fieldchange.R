# Change of the signal in deep white matter from the weaker to the stronger
# transmit field. data/people_changes.csv is written by tools/extract_data.py.
groups <- c("Different places", "Mirrored places", "Repeat visits")
d <- read_data("people_changes.csv") |>
  mutate(group = factor(groups[1 + cumsum(c(0, diff(y)) > 1)], levels = groups),
         label = str_replace(label, "person (\\d) pair", "Person \\1, pair"))
keys <- c("Measured", "Predicted")
p <- ggplot(d, aes(y = y)) +
  geom_vline(xintercept = 0, colour = "gray55", linewidth = 0.4) +
  geom_segment(aes(x = measured, xend = model, yend = y), colour = "gray80", linewidth = 0.9) +
  geom_point(aes(x = measured, colour = keys[1], shape = keys[1]), size = 2) +
  geom_point(aes(x = model, colour = keys[2], shape = keys[2]), size = 2.8) +
  facet_wrap(~group, labeller = \(x) list(panel(LETTERS[1:3], groups)), ncol = 1, scales = "free_y", space = "free_y") +
  scale_colour_manual(values = set_names(c(ink, col_vlab), keys)) +
  scale_shape_manual(values = set_names(c(16, 18), keys)) +
  scale_y_reverse(breaks = d$y, labels = d$label, expand = expansion(add = 0.6)) +
  scale_x_continuous(breaks = c(-100, 0, 100, 200), limits = c(-100, 240), labels = number) +
  labs(x = "Change in the uniform image (points)", y = NULL) +
  theme_rows() + theme(strip.text = element_markdown(hjust = 0, size = base, face = "plain"))
save_figure(p, "fieldchange", 112, 120)
