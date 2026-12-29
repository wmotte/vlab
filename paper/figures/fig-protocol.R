# Four scans of one visit, measured and predicted. Images from
# tools/render_protocol.py. Measurements: GUFI Traveling Heads 2.0 (CC BY 4.0).
scans <- tribble(
  ~key,      ~title,                                  ~low,   ~high,   ~change,
  "mp2rage", "*T*<sub>1</sub>, MP2RAGE",              "0.8",  "2.6 s", "0.6 s",
  "flash",   "*T*<sub>1</sub>, two flip angles",      "0.8",  "2.6 s", "0.6 s",
  "t2star",  "*T*<sub>2</sub>*, multi-echo",          "10",   "60 ms", "20 ms",
  "mt",      "Magnetization transfer",                "0",    "0.35",  "0.2") |>
  mutate(title = str_replace(title, "sub>\\*", "sub>&#42;"))
w <- 35
h <- image_height("protocol-1-flash-measured", w)
step_x <- 39
left <- 8
bars <- 23
height <- bars + 3 * h + 2 * 1.5 + 7
p <- canvas(full_width, height)
for (j in 1:3) {
  y <- bars + (3 - j) * (h + 1.5)
  p <- p + rich(2.5, y + h / 2, c(panel("A", "Measured"), panel("B", "Predicted"),
                                  panel("C", "Predicted \u2212 measured"))[j],
                size = base, angle = 90)
  for (i in 1:4) {
    p <- p + put_image(sprintf("protocol-1-%s-%s", scans$key[i],
                               c("measured", "predicted", "difference")[j]),
                       left + (i - 1) * step_x, y, w, if (j == 3) map_diff)
  }
}
for (i in 1:4) {
  x <- left + (i - 1) * step_x
  p <- p + rich(x + w / 2, height - if (i == 4) 2.2 else 2.5, scans$title[i], size = base) +
    put_bar(x + 6, 13.5, w - 12, map_gray, c(scans$low[i], scans$high[i])) +
    put_bar(x + 6, 4.5, w - 12, map_diff, c(paste0("\u2212", scans$change[i]), "0", scans$change[i]))
}
p <- p +
  note(1, c(14.6, 5.6), c("A, B", "C"), hjust = 0) +
  # 0.75 mm voxels, 176 voxels wide
  annotate("segment", x = left - 1, xend = left - 1 + 30 / (0.75 * 176) * w, y = bars - 0.8,
           linewidth = 0.8, colour = ink) +
  note(left - 1 + 15 / (0.75 * 176) * w, bars - 1.6, "3 cm", vjust = 1, colour = ink)
save_figure(p, "protocol", height)
