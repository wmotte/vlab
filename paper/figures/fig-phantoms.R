# Four phantoms at 1.5T and 3T. data/phantoms_*.csv are written by tools/extract_data.py from
# the comparisons with open phantom scans.
models <- c("vlab", "One exponential")
colours <- scale_colour_manual(values = set_names(c(col_vlab, col_alt), models), limits = models, labels = mono)
shapes <- scale_shape_manual(values = set_names(c(16, 1), models), limits = models, labels = mono)
nist <- read_data("phantoms_nist.csv") |>
  mutate(model = if_else(model == "vlab", models[1], models[2]),
         map = if_else(map == "T1", "*T*<sub>1</sub>", "*T*<sub>2</sub>"))
a <- ggplot(nist, aes(vial, 100 * deviation, colour = model, shape = model)) +
  geom_hline(yintercept = 0, colour = "gray70", linewidth = 0.4) +
  geom_point(size = 1.6, stroke = 0.7) + colours + shapes +
  facet_grid(map ~ field, scales = "free_y") +
  scale_x_continuous(breaks = c(1, 4, 7, 10)) + scale_y_continuous(labels = number) +
  labs(title = panel("A", "System phantom"), x = "Vial", y = "Deviation (%)") +
  theme(strip.text.x = element_markdown(face = "plain", size = small),
        strip.text.y = element_markdown(face = "plain", size = small, angle = 0))

echoes <- read_data("phantoms_echoes.csv") |> pivot_longer(c(vlab, simple), names_to = "model") |>
  mutate(model = if_else(model == "vlab", models[1], models[2]))
b <- ggplot(echoes, aes(tube, 100 * value, colour = model, shape = model)) +
  geom_hline(yintercept = 3, colour = col_wrong, linewidth = 0.4, linetype = 2) +
  geom_point(size = 1.8, stroke = 0.7) + colours + shapes +
  scale_x_continuous(breaks = 1:9) + scale_y_continuous(limits = c(0, 4.5)) +
  labs(title = panel("B", "Nine tubes, unseen echoes"), x = "Tube", y = "Error (%)") +
  guides(colour = "none", shape = "none")

finger <- read_data("phantoms_fingerprint.csv") |> pivot_longer(c(before, after)) |>
  mutate(name = factor(name, c("before", "after")), id = paste(scanner, tube))
c <- ggplot(finger, aes(name, 100 * value)) +
  geom_hline(yintercept = 3, colour = col_wrong, linewidth = 0.4, linetype = 2) +
  geom_line(aes(group = id), colour = "gray80", linewidth = 0.35) +
  geom_point(colour = col_vlab, size = 1.5) +
  scale_x_discrete(labels = c("As predicted", "One factor\nper spiral arm"), expand = expansion(add = 0.45)) +
  scale_y_continuous(limits = c(0, 9), breaks = c(0, 3, 6, 9)) +
  labs(title = panel("C", "Fingerprinting, 27 tubes"), x = NULL, y = "Error (%)")

tubes <- c("20 mM", "27 mM", "40 mM, agar", "60 mM, agar", "70 mM, agar")
cest <- read_data("phantoms_cest.csv") |> mutate(tube = factor(tubes[tube], tubes))
sources <- c("Measured", "vlab")
d <- ggplot(cest, aes(ppm)) +
  geom_line(aes(y = vlab, colour = "vlab"), linewidth = 0.6) +
  geom_point(aes(y = measured, colour = "Measured"), size = 0.7) +
  facet_wrap(~tube, nrow = 1) + scale_x_reverse(breaks = c(3, 0, -3), labels = number) +
  scale_colour_manual(values = set_names(c(ink, col_vlab), sources), limits = sources, labels = mono) +
  scale_y_continuous(limits = c(0, 1), breaks = c(0, 0.5, 1)) +
  labs(title = panel("D", "L-arginine phantom"), x = "Frequency offset (ppm)", y = "Relative signal") +
  theme(strip.text = element_markdown(face = "plain", size = small))
top <- (a | b | c) + plot_layout(widths = c(1.35, 1, 0.95), guides = "collect") & theme(legend.position = "bottom")
p <- wrap_elements(full = top) / wrap_elements(full = d) + plot_layout(heights = c(1.3, 1))
save_figure(p, "phantoms", 140)
