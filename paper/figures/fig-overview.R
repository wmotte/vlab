# Workflow of the study. The images come from tools/render_{rat,mice,epi,protocol}.py
# (rat: SIGMA template; sources of the others in the captions of their own
# figures). The sequence diagram is a drawing. The counts are those of section 3.1.
w <- 46; h <- image_height("rat-sagittal-measured", w)
low_h <- 38                                       # height of B and C
low <- low_h + 5; high <- low + h + 9            # lower edges of the two brains
top <- high + h
height <- top + 11
mid <- (low + top) / 2

# ---- A: the same file on both scanners
trace <- function(points, y) {
  annotate("path", x = points$x, y = y + points$y, colour = ink, linewidth = 0.45)
}
pulses <- tibble(x = c(9.5, 10.5, 10.5, 11.2, 11.2, 15, 15, 15.8, 15.8, 20.5, 20.5, 21.3, 21.3, 26, 26, 26.8, 26.8, 31),
                 y = c(0, 0, 3, 3, 0, 0, 5.5, 5.5, 0, 0, 5.5, 5.5, 0, 0, 5.5, 5.5, 0, 0))
lobe <- function(x) tibble(x = x + c(0, 0.4, 1.5, 1.9), y = c(0, 3.2, 3.2, 0))
gradients <- bind_rows(tibble(x = 9.5, y = 0),
                       map_dfr(c(15.4, 20.9, 26.4), \(s) lobe(s - 2.5) |> bind_rows(lobe(s + 0.8))),
                       tibble(x = 31, y = 0))
seq_w <- 34; brain_x <- 45; map_x <- full_width - w; map_y <- mid - h / 2
panel_a <- c(
  rich(0, height - 2.5, panel("A", "Rat brain at 11.7T"), size = base, hjust = 0),
  put_box(0, mid - 18, seq_w, 36),
  rich(seq_w / 2, mid + 14.2, "Sequence", size = base),
  note(2, mid + c(6.5, -2, -10.5), c("RF", "G", "ADC"), hjust = 0, vjust = 0.2),
  trace(pulses, mid + 6), trace(gradients, mid - 2.5),
  annotate("segment", x = 9.5, xend = 31, y = mid - 11, colour = ink, linewidth = 0.45),
  annotate("rect", xmin = c(17.8, 23.3, 28.8) - 0.6, xmax = c(17.8, 23.3, 28.8) + 1.4, ymin = mid - 11, ymax = mid - 8,
           fill = "gray85", colour = ink, linewidth = 0.4),
  put_arrow(c(seq_w, 39, 39, 44), c(mid + 7, mid + 7, high + h / 2, high + h / 2)),
  put_arrow(c(seq_w, 39, 39, 44), c(mid - 7, mid - 7, low + h / 2, low + h / 2)),
  put_image("rat-sagittal-measured", brain_x, high, w), put_image("rat-sagittal-simulated", brain_x, low, w),
  rich(brain_x, high + h + 2.6, "Measured", size = small, hjust = 0),
  rich(brain_x, low + h + 2.6, "Simulated", size = small, hjust = 0),
  put_arrow(c(brain_x + w + 1, 102, 102, map_x - 1), c(high + h / 2, high + h / 2, mid + 2, mid + 2)),
  put_arrow(c(brain_x + w + 1, 102, 102, map_x - 1), c(low + h / 2, low + h / 2, mid - 2, mid - 2)),
  put_image("rat-sagittal-difference", map_x, map_y, w, map_diff),
  rich(map_x, map_y + h + 2.6, "Simulated \u2212 measured", size = small, hjust = 0),
  put_bar(map_x + 10, map_y - 5, w - 20, map_diff, c("\u22120.3", "0", "0.3")))

# ---- B and C: tests of the calculation, then comparisons with scans
rows <- c(30, 22, 14, 6)
panel_b <- c(
  rich(0, low_h - 2, panel("B", "Verification of the calculation"), size = base, hjust = 0),
  note(7.5, rows, c("54", "100", "7", "51"), hjust = 1, colour = col_vlab, size = base, fontface = "bold"),
  note(10, rows, c("sequences with a known solution", "random sequences", "clinical sequences", "exchange cases"),
       hjust = 0, colour = ink),
  note(10, rows - 3.2, c("echoes, gradient ramps, frequency offsets", "separate reference, three simulators", "separate reference, three simulators", "BMCTool"),
       hjust = 0))
# The sphere without the black corners of its image, darker so that its bright edge shows on white
sphere <- png::readPNG("data/img-epi-corrected.png")
n <- dim(sphere)[1:2]
inside <- (col(sphere[, , 1]) - 68.5)^2 + (row(sphere[, , 1]) - 74.5)^2 < 59^2
sphere <- array(c(rep(0.8 * sphere[, , 1], 3), inside), c(n, 4))
tile <- 21; at <- 68 + (0:3) * (tile + (full_width - 68 - 4 * tile) / 3); middle <- 18.5
shown <- c("rat-coronal-measured", "mouse-10khz-measured", "protocol-1-mp2rage-measured")
wide <- c(tile, tile, 16.5)
panel_c <- c(
  rich(68, low_h - 2, panel("C", "Validation with published scans"), size = base, hjust = 0),
  put_raster(sphere, at[1], middle - tile * n[1] / n[2] / 2, tile, tile * n[1] / n[2]),
  pmap(list(shown, at[-1], wide), \(name, x, w) put_image(name, x + (tile - w) / 2, middle - image_height(name, w) / 2, w)),
  note(at + tile / 2, 5.5, c("Phantoms", "Rat", "Mouse", "Human"), colour = ink),
  note(at + tile / 2, 2.3, c("0.55 to 7T, small bore", "11.7T", "15.2T", "3T, 7T")))
p <- canvas(full_width, height) + panel_a + panel_b + panel_c
save_figure(p, "overview", height)
