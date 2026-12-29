# The human brain at 7T, measured and simulated. Images from
# tools/render_people.py. Measurements: CFMM-7T (CC BY 4.0).
views <- c(measured = "Measured", field = "Transmit field", simulated = "Simulated",
           difference = "Simulated \u2212 measured")
w <- 35; left <- 6
step <- (full_width - left - w) / 3
h <- image_height("people-c001-measured", w)
bars <- 11
height <- bars + 2 * h + 2 + 7
maps <- list(NULL, map_field, NULL, map_diff)
p <- canvas(full_width, height)
for (i in 1:4) {
  x <- left + (i - 1) * step
  p <- p + rich(x, height - 2.5, panel(LETTERS[i], views[i]), size = base, hjust = 0) +
    put_image(sprintf("people-c001-%s", names(views)[i]), x, bars + h + 2, w, maps[[i]]) +
    put_image(sprintf("people-c003-%s", names(views)[i]), x, bars, w, maps[[i]])
}
p <- p + rich(2.5, bars + h / 2 + c(h + 2, 0), c("**First person**", "**Second person**"), size = base, angle = 90)
bar <- function(i, colours, labels) put_bar(left + (i - 1) * step + 6, 5, w - 12, colours, labels)
p <- p +
  bar(1, map_gray, c("0", "2\u00a0866")) + bar(2, map_field, c("0.4", "1.3")) +
  bar(3, map_gray, c("0", "2\u00a0866")) + bar(4, map_diff, c("\u2212600", "0", "600")) +
  # 0.5 mm per pixel, 305 pixels wide
  annotate("segment", x = left, xend = left + 60 / 305 * w, y = bars + 1.5, linewidth = 0.8, colour = ink) +
  note(left + 30 / 305 * w, bars + 0.7, "3 cm", vjust = 1, colour = ink)
save_figure(p, "peopleimages", height)
