# The graphical interface: the editor with a turbo spin echo for the rat brain, and the scan of
# that sequence. Screenshots of `vlab ui` at 1040 pixels wide; object: Waxholm Space atlas.
shown <- c("gui-editor" = "Sequence editor", "gui-scan" = "Virtual scan of the same sequence")
h <- set_names(map_dbl(names(shown), image_height, width = full_width), names(shown))
title <- 6
height <- sum(h) + 2 * title + 3
p <- canvas(full_width, height)
top <- height
for (i in 1:2) {
  y <- top - title - h[[i]]
  p <- p +
    rich(0, top - 2.5, panel(LETTERS[i], shown[[i]]), size = base, hjust = 0) +
    put_image(names(shown)[i], 0, y, full_width) +
    annotate("rect", xmin = 0, xmax = full_width, ymin = y, ymax = y + h[[i]], fill = NA,
             colour = "gray70", linewidth = 0.3)
  top <- y - 3
}
save_figure(p, "gui", height)
