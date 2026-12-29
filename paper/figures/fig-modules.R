# Four modules against open measurements. data/modules_*.csv are written by
# tools/extract_data.py from the comparisons with open scans.
sources <- c("Scanner", "vlab")
flow <- read_data("modules_flow.csv")
a <- ggplot(flow, aes(rpm, ratio, colour = source, shape = source)) +
  geom_line(linewidth = 0.5) + geom_point(size = 2.2) +
  scale_colour_manual(values = set_names(c(ink, col_vlab), sources), limits = sources, labels = mono) +
  scale_shape_manual(values = set_names(c(1, 16), sources), limits = sources, labels = mono) +
  scale_x_continuous(breaks = c(50, 200, 500)) +
  scale_y_continuous(limits = c(1, 1.16), breaks = seq(1, 1.15, 0.05)) +
  labs(title = panel("A", "Rotating cylinder"), x = "Revolutions per minute", y = "Long / short axis") +
  theme(legend.position = "inside", legend.position.inside = c(0.22, 0.86))

fat <- read_data("modules_fat.csv") |> mutate(scan = if_else(off == 1, "Error over 3 points", "Within 3 points"))
b <- ggplot(fat, aes(true, found)) +
  annotate("segment", x = 0, y = 0, xend = 100, yend = 100, colour = "gray75", linewidth = 0.5) +
  geom_point(aes(colour = scan, shape = scan), size = 1.5, stroke = 0.6) +
  scale_colour_manual(values = c("Within 3 points" = col_vlab, "Error over 3 points" = col_wrong)) +
  scale_shape_manual(values = c("Within 3 points" = 16, "Error over 3 points" = 4)) +
  labs(title = panel("B", "Fat phantom, 28 scans"), x = "Known fat fraction (%)", y = "Estimated (%)") +
  theme(legend.position = "inside", legend.position.inside = c(0.72, 0.16))

gaba <- read_data("modules_gaba.csv") |> mutate(edit = factor(edit, c("Editing on", "Editing off")), window = ppm > 2.6)
c <- ggplot(gaba, aes(ppm, group = window)) +
  geom_line(aes(y = measured), colour = ink, linewidth = 0.35) +
  geom_line(aes(y = vlab), colour = col_vlab, linewidth = 0.6) +
  facet_wrap(~edit) + scale_x_reverse(breaks = c(3, 2.6, 2.2)) +
  labs(title = panel("C", "GABA, unseen series"), x = "Frequency (ppm)", y = "Signal per mM (a.u.)") +
  theme(strip.text = element_markdown(face = "plain", size = small))

pns <- read_data("modules_pns.csv")
d <- ggplot(pns, aes(rise)) +
  geom_line(data = distinct(pns, axis, rise, vlab), aes(y = vlab, linetype = "assumed scale"), colour = col_vlab, linewidth = 0.6) +
  geom_line(data = drop_na(pns, scaled), aes(y = scaled, linetype = "fitted scale"), colour = col_vlab, linewidth = 0.6) +
  geom_point(data = drop_na(pns, measured), aes(y = measured, shape = site), colour = ink, size = 1.8) +
  facet_wrap(~axis, labeller = as_labeller(\(x) paste0("*", x, "* axis"))) +
  scale_shape_manual(values = c(Berkeley = 1, Erlangen = 16)) +
  scale_linetype_manual(values = c("assumed scale" = "solid", "fitted scale" = "22"),
                        labels = \(x) paste0(mono("vlab"), ", ", x)) +
  guides(shape = guide_legend(order = 1), linetype = guide_legend(order = 2, keywidth = unit(7, "mm"))) +
  scale_x_continuous(breaks = c(0.2, 0.6)) + scale_y_continuous(limits = c(0, 210)) +
  labs(title = panel("D", "Nerve stimulation"), x = "Rise time (ms)", y = "Threshold (mT/m)") +
  theme(strip.text = element_markdown(face = "plain", size = small), legend.box = "vertical",
        legend.spacing.y = unit(0, "mm"), legend.margin = margin(0, 0, 0, 0))
save_figure((a | b) / (c | d), "modules", 135)
