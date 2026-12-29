# The mouse brain, measured and predicted. Images from tools/render_mice.py.
# Measurements: Jin 2026 (CC BY 4.0).
views <- c(measured = "Measured", predicted = "Predicted", difference = "Predicted \u2212 measured")
w <- 45; left <- 7; step <- 54
h <- image_height("mouse-10khz-measured", w)
rows <- c(`10khz` = "10 kHz", `2khz` = "2 kHz")
y <- c(bars <- 11, 0); y <- c(bars + h + 9, bars)
p <- canvas(full_width, y[1] + h + 7)
for (j in 1:2) {
  p <- p + rich(2.5, y[j] + h / 2, sprintf("**%s**", rows[j]), size = base, angle = 90)
  for (i in 1:3) p <- p + put_image(sprintf("mouse-%s-%s", names(rows)[j], names(views)[i]),
                                    left + (i - 1) * step, y[j], w, if (i == 3) map_diff)
}
for (i in 1:3) {
  p <- p + rich(left + (i - 1) * step, y[1] + h + 4, panel(LETTERS[i], views[i]), size = base, hjust = 0)
}
gray_x <- left + (w + step - 28) / 2
p <- p +
  put_bar(gray_x, y[1] - 4, 28, map_gray, c("0.25", "0.65")) +
  put_bar(gray_x, y[2] - 6, 28, map_gray, c("0.08", "0.32")) +
  put_bar(left + 2 * step + (w - 28) / 2, y[2] - 6, 28, map_diff, c("\u22120.1", "0", "0.1"))
save_figure(p, "miceimages", y[1] + h + 7)
