# The MR Loop: where the virtual scanner sits in the larger plan. Blue is what
# exists, orange is the lesion, everything else is gray. A drawing, except for
# the spins in B (figure "spins"), the simulated brains in D (rat: SIGMA, human:
# GUFI) and the measured brains under "Real MR scanner" (same sources, CC BY 4.0).
lesion <- col_alt; lesion_text <- "#A86E00"       # darker, to be legible as text
top_y <- 105.5; top_h <- 63                       # row of A, B and D
low_h <- 95.5                                    # row of C
height <- top_y + top_h + 11
a_x <- 3; a_w <- 40; b_x <- 57; b_w <- 46; d_x <- 117; d_w <- 40
loop_y <- top_y - 2.8                            # lower edge of the box around the loop

frame <- function(x, y, w, h, built = FALSE) {
  if (built) put_box(x, y, w, h, fill = "#EEF5FA", colour = col_vlab, linewidth = 1.8)
  else put_box(x, y, w, h, colour = "gray55", linewidth = 1, linetype = "44")
}
heading <- function(x, y, tag, title, status, built = FALSE) {
  list(rich(x + 3, y - 4.5, panel(tag, mono(title, base)), size = base, hjust = 0),
       note(x + 3.4, y - 9, status, hjust = 0, colour = if (built) col_vlab else quiet, fontface = "italic"))
}
steps <- function(x, y, labels, colour = quiet) {
  list(note(x, y - 4.6 * (seq_along(labels) - 1), seq_along(labels), hjust = 0, colour = colour, fontface = "bold"),
       note(x + 4, y - 4.6 * (seq_along(labels) - 1), labels, hjust = 0, colour = ink))
}

put_circle <- function(x, y, r, fill) {
  annotation_custom(grid::circleGrob(r = unit(r, "mm"), gp = grid::gpar(fill = fill, col = "gray45", lwd = 1)),
                    x, x, y, y)
}

# ---- A: a stack of sequence versions
card <- function(x, y) put_box(x, y, 29, 23, colour = "gray60", linewidth = 0.8, radius = 0.8)
trace <- function(points, x, y) {
  annotate("path", x = x + points$x, y = y + points$y, colour = ink, linewidth = 0.4)
}
rf <- tibble(t = seq(-1, 1, length.out = 61), y = 4.6 * exp(-(2.2 * t)^2) * cos(6 * t))
pulse <- bind_rows(tibble(x = 0, y = 0), tibble(x = 3 + 2.6 * rf$t, y = rf$y), tibble(x = 19, y = 0))
lobes <- tibble(x = c(0, 1, 1.5, 4.5, 5, 7, 7.4, 9.6, 10, 10.4, 17.6, 18, 19),
                y = c(0, 0, 2.6, 2.6, 0, 0, -2.2, -2.2, 0, 2, 2, 0, 0))
sx <- a_x + 5; sy <- top_y + 22
panel_a <- c(
  frame(a_x, top_y, a_w, top_h), heading(a_x, top_y + top_h, "A", "Virtual MR physicist", "Still to be built"),
  card(sx + 4, sy + 4), card(sx + 2, sy + 2), card(sx, sy),
  note(sx + 1.5, sy + c(15.5, 9, 2.8), c("RF", "G", "ADC"), hjust = 0, vjust = 0),
  trace(pulse, sx + 8.7, sy + 15.8), trace(lobes, sx + 8.7, sy + 9.8),
  annotate("segment", x = sx + 8.7, xend = sx + 27.7, y = sy + 3, linewidth = 0.4, colour = ink),
  annotate("rect", xmin = sx + 19.1, xmax = sx + 26.3, ymin = sy + 3, ymax = sy + 5.6, fill = "gray85",
           colour = ink, linewidth = 0.4),
  steps(a_x + 4, top_y + 15.5, c("Read the result", "State a hypothesis", "Change the sequence")))

# ---- B: the same voxel on two grids of spins, the decision, and the fields of
# Table 'summary' at which scans were compared
square <- 14.5; by <- top_y + 35.3
spins <- function(file, x, colour) {
  dots <- read_data(file) |> filter(abs(x) <= 0.12, abs(y) <= 0.12)
  list(put_box(x, by, square, square, colour = "gray60", radius = 0.5),
       annotate("point", x = x + square / 2 + dots$x / 0.13 * square / 2,
                y = by + square / 2 + dots$y / 0.13 * square / 2, colour = colour, size = 0.45))
}
chip_w <- c(7.6, 6.2, 4.8, 4.8, 7.6, 7.6)
chip_x <- b_x + (b_w - sum(chip_w) - 5 * 0.8) / 2 + cumsum(c(0, head(chip_w, -1) + 0.8))
left <- b_x + 6; right <- b_x + b_w - 6 - square; centre_b <- b_x + b_w / 2
no <- b_x + 10.5; yes <- b_x + b_w - 10.5; out_y <- top_y + 15
panel_b <- c(
  frame(b_x, top_y, b_w, top_h, TRUE),
  heading(b_x, top_y + top_h, "B", "Virtual MR scanner, vlab", "Built and tested in this paper", TRUE),
  spins("spins_points.csv", left, col_vlab), spins("spins_points_second.csv", right, okabe[["skyblue"]]),
  note(c(left, right) + square / 2, by - 2.4, c("Spin grid 1", "Spin grid 2")),
  annotate("path", x = c(left, left, right + square, right + square), y = by - c(4.6, 6, 6, 4.6), colour = "gray45",
           linewidth = 0.5),
  put_arrow(rep(centre_b, 2), c(by - 6, by - 9)),
  rich(centre_b, top_y + 24.3, "**Safe, and same signal?**", size = base),
  put_arrow(c(centre_b - 1.5, centre_b - 1.5, no, no), top_y + c(22, 20, 20, 17.2)),
  put_arrow(c(centre_b + 1.5, centre_b + 1.5, yes, yes), top_y + c(22, 20, 20, 17.2), colour = col_vlab),
  note(no, out_y, "No: refused"), note(yes, out_y, "Yes: images", colour = col_vlab),
  annotate("segment", x = b_x + 3, xend = b_x + b_w - 3, y = top_y + 11.8, linewidth = 0.3, colour = "gray75"),
  note(centre_b, top_y + 9, "Compared with scans at", colour = ink),
  map2(chip_x, chip_w, \(x, w) put_box(x, top_y + 2.4, w, 4.4, colour = col_vlab, linewidth = 0.8, radius = 0.8)),
  note(chip_x + chip_w / 2, top_y + 4.6, c("0.55T", "1.5T", "3T", "7T", "11.7T", "15.2T"), colour = col_vlab))

# ---- C: is the lesion more conspicuous than healthy cortex?
s <- seq(0, 1, length.out = 121)
healthy <- dnorm(s, 0.33, 0.12); ill <- dnorm(s, 0.68, 0.12)
dx <- d_x + 4; dw <- d_w - 8; dy <- top_y + 25
curve <- function(value, colour) {
  list(annotate("polygon", x = dx + c(0, s, 1) * dw, y = dy + c(0, value, 0) * 4.6, fill = colour, alpha = 0.35),
       annotate("path", x = dx + s * dw, y = dy + value * 4.6, colour = colour, linewidth = 0.6))
}
panel_score <- c(
  frame(d_x, top_y, d_w, top_h), heading(d_x, top_y + top_h, "C", "Score", "Still to be built"),
  curve(healthy, "gray50"), curve(ill, lesion),
  annotate("segment", x = dx, xend = dx + dw, y = dy, linewidth = 0.4, colour = ink),
  note(dx + c(0.27, 0.74) * dw, dy + 20, c("Healthy", "Pathology"), vjust = 0,
       colour = c("gray35", lesion_text)),
  note(dx + dw / 2, dy - 2.8, "Signal intensity"),
  put_arrow(dx + c(0.33, 0.68) * dw, rep(dy + 17.6, 2), colour = lesion_text),
  rich(d_x + d_w / 2, top_y + 16, "**To be maximised:**", size = base),
  note(d_x + d_w / 2, top_y + 8, "contrast of pathology\nagainst the variation\nof healthy tissue", colour = ink))

# ---- D: a rat and a human brain, one site of each without and with a lesion
c_w <- b_x + b_w
tile_w <- 25; tile_h <- 17; t1 <- 39.5; t2 <- 74.5
n <- 240
# Gray levels of fluid, cortex and white matter below a curved surface
cortex <- function(thickness, blur, bend, white) {
  u <- matrix(seq(-1, 1, length.out = n), n, n, byrow = TRUE)
  depth <- matrix(seq(0, 9, length.out = n), n, n) - 1 - bend * (1 - cos(2.6 * u))
  local <- exp(-(u / 0.55)^4)
  edge <- 2.9 + (thickness - 2.9) * local
  width <- 0.12 + (blur - 0.12) * local
  level <- 0.95 - 0.42 * plogis(depth / 0.08) - (0.53 - white) * plogis((depth - edge) / width)
  matrix(gray(level), n, n)
}
species <- function(name, picture, width, at, middle, bend, white) {
  tall <- image_height(picture, width); x <- 19.5 - width / 2; y <- middle - tall / 2
  site <- c(x + at[1] * width, y + at[2] * tall); half <- 1.6; flat <- half * tile_h / tile_w; low <- middle - tile_h / 2
  c(list(put_image(picture, x, y, width)),
    list(annotate("segment", x = site[1] + half, xend = t1, y = site[2] + c(flat, -flat), yend = low + c(tile_h, 0),
                  colour = "gray60", linewidth = 0.3),
         annotate("rect", xmin = site[1] - half, xmax = site[1] + half, ymin = site[2] - flat, ymax = site[2] + flat,
                  fill = NA, colour = "white", linewidth = 0.9),
         annotate("rect", xmin = site[1] - half, xmax = site[1] + half, ymin = site[2] - flat, ymax = site[2] + flat,
                  fill = NA, colour = ink, linewidth = 0.4),
         put_raster(cortex(2.9, 0.12, bend, white), t1, low, tile_w, tile_h),
         put_raster(cortex(4.6, 0.75, bend, white), t2, low, tile_w, tile_h),
         annotate("rect", xmin = c(t1, t2), xmax = c(t1, t2) + tile_w, ymin = low, ymax = low + tile_h, fill = NA,
                  colour = c("gray50", "#C99846"), linewidth = c(0.4, 0.55)),
         put_arrow(c(t1 + tile_w + 1.2, t2 - 1.4), rep(middle, 2)),
         note(19.5, y - 2.6, name, colour = ink)))
}
# Lesions drawn into the simulated human brain: a window of 140 by 90 voxels,
# five times finer, with gray levels like those of the scan that shows the lesion
finer <- function(m, rows, columns) {            # linear interpolation
  i <- pmin(floor(rows), nrow(m) - 1); j <- pmin(floor(columns), ncol(m) - 1)
  v <- rows - i; u <- matrix(columns - j, length(rows), length(columns), byrow = TRUE)
  (1 - v) * ((1 - u) * m[i, j] + u * m[i, j + 1]) + v * ((1 - u) * m[i + 1, j] + u * m[i + 1, j + 1])
}
brain <- png::readPNG("data/img-protocol-1-mp2rage-predicted.png")
rows <- seq(60, 150, by = 0.2); columns <- seq(20, 160, by = 0.2)
slice <- finer(brain[, , 1], rows, columns)
px <- matrix(columns, length(rows), length(columns), byrow = TRUE); py <- matrix(rows, length(rows), length(columns))
fluid <- plogis((slice - 0.75) / 0.05)
set.seed(4)
mottle <- finer(matrix(runif(35 * 35), 35), seq(1, 23, length.out = length(rows)), seq(1, 35, length.out = length(columns)))
# 1 inside an irregular outline, 0 outside; turn in degrees
blob <- function(x, y, rx, ry, turn = 0, soft = 0.08, rough = 0.1) {
  a <- turn * pi / 180; dx <- px - x; dy <- py - y
  u <- (dx * cos(a) + dy * sin(a)) / rx; v <- (dy * cos(a) - dx * sin(a)) / ry
  angle <- atan2(v, u); edge <- 1; phase <- runif(5, 0, 2 * pi)
  for (k in 2:6) edge <- edge + rough * 1.6 / k * cos(k * angle + phase[k - 1])
  plogis((edge - sqrt(u^2 + v^2)) / soft)
}
blend <- function(level, share, new) level * (1 - share) + share * new
# Iron darkens the rim, the clot inside is uneven, and edema surrounds it
hemorrhage <- function() {
  level <- approx(c(0, 0.15, 0.55, 0.75, 1), c(0.40, 0.43, 0.56, 0.7, 0.92), slice)$y
  set.seed(11); edema <- blob(129, 101, 20, 27, -8, 0.12, 0.16)
  level <- blend(level, edema * (1 - fluid) * 0.85, 0.74)
  set.seed(7); clot <- blob(128, 101, 12.5, 18.5, -8, 0.035, 0.13)
  set.seed(7); core <- blob(128, 101, 9.3, 14.8, -8, 0.1, 0.13)
  level <- blend(level, clot, 0.04)
  blend(level, core, 0.16 + 0.34 * mottle)
}
# Diffusion weighting: fluid is dark, and the territory of one artery is bright,
# from the edge of the deep white matter to the surface, most of all the cortex
infarct <- function() {
  columns <- columns - 18; px <- px - 18            # a window that reaches the surface
  slice <- finer(brain[, , 1], rows, columns); inside <- finer(brain[, , 4], rows, columns)
  level <- approx(c(0, 0.15, 0.55, 0.75, 1), c(0.27, 0.29, 0.42, 0.24, 0.05), slice)$y
  # Wide at the surface and narrower toward the ventricle, with a wavy border
  dx <- px - 18; dy <- (py - 104) / (1 - 0.35 * plogis((px - 38) / 5))
  angle <- atan2(dy / 27, dx / 38)
  edge <- 1 + 0.05 * cos(3 * angle + 1) + 0.045 * cos(7 * angle + 2) + 0.03 * cos(12 * angle)
  share <- plogis((edge - sqrt((dx / 38)^2 + (dy / 27)^2)) / 0.03)
  bright <- approx(c(0, 0.15, 0.55, 0.75, 1), c(0.76, 0.79, 0.97, 0.6, 0.25), slice)$y - 0.12 * mottle
  blend(level, share, bright) * plogis((inside - 0.5) / 0.1)
}
# Magnetization transfer: myelin is bright, so lesions without it are dark. They
# lie against the ventricles, at right angles to them, and deeper
demyelination <- function() {
  level <- approx(c(0, 0.15, 0.55, 0.75, 1), c(0.80, 0.77, 0.52, 0.28, 0.06), slice)$y
  set.seed(5)
  spots <- list(c(64, 63, 8, 5.5, 40), c(119, 66, 6, 4.5, -40), c(125, 92, 8, 5.5, -10), c(121, 99, 6, 4, 25),
                c(55, 133, 9, 6.5, -25), c(50, 126, 5, 5, 0), c(122, 140, 7, 5, 30), c(48, 88, 4.2, 3.4, 20),
                c(141, 118, 3.2, 2.6, 0))
  all <- reduce(map(spots, \(s) blob(s[1], s[2], s[3], s[4], s[5], 0.14, 0.13)), pmax)
  blend(level, all * (1 - fluid), 0.30 + 0.08 * mottle)
}
other <- function(x, name, picture, drop = 0) {
  tall <- tile_w * length(rows) / length(columns)
  list(put_raster(matrix(gray(pmin(1, pmax(0, picture))), nrow(picture)), x, 3.5, tile_w, tall),
       annotate("rect", xmin = x, xmax = x + tile_w, ymin = 3.5, ymax = 3.5 + tall, fill = NA,
                colour = "#C99846", linewidth = 0.55),
       rich(x + tile_w / 2, 22 - drop, name, colour = lesion_text))
}
panel_brain <- c(
  frame(0.5, 0.5, c_w - 0.5, low_h - 0.5),
  heading(0.5, low_h, "D", "Virtual brain with pathology", "Still to be built"),
  note(c(t1, t2) + tile_w / 2, low_h - 15.4, c("Healthy cortex", "Example: focal\ncortical dysplasia"), vjust = 0,
       colour = c("gray35", lesion_text)),
  species("Rodent, preclinical", "rat-sagittal-simulated", 30, c(0.60, 0.80), low_h - 25.5, 0.25, 0.30),
  species("Human", "protocol-1-mp2rage-predicted", 18.5, c(0.84, 0.82), low_h - 48.7, 1.6, 0.15),
  # Other lesions can take the place of FCD
  annotate("segment", x = 4, xend = c_w - 3.5, y = 29.4, linewidth = 0.3, colour = "gray75"),
  rich(3.5, 26.3, "**Other pathologies**", size = base, hjust = 0),
  other(7, "Haemorrhage (*T*<sub>2</sub>\\*)", hemorrhage(), 0.25), other(t1, "Acute infarct (DWI)", infarct()),
  other(t2, "Demyelination (MT)", demyelination()))

# ---- The way round, and the way out
mid <- top_y + 37; lane <- top_y + top_h + 5
centre <- \(x, w) x + w / 2
out_x <- centre(d_x, d_w); real_x <- 2 * out_x - 159.5; stops <- c(72.5, 48.8, 21)
vials <- tibble(angle = seq(0, 300, 60) * pi / 180, x = 5 * cos(angle), y = 5 * sin(angle),
                shade = gray(seq(0.9, 0.3, length.out = 6)))
real <- function(picture, y, width) {
  put_image(picture, out_x - width / 2, y - image_height(picture, width) / 2, width)
}
round_trip <- c(
  put_arrow(c(a_x + a_w, b_x) + c(0.8, -1), c(mid, mid), linewidth = 0.9, length = 2.4),
  put_arrow(c(b_x + b_w, d_x) + c(1, -0.8), c(out_y, out_y), linewidth = 0.9, length = 2.4),
  put_arrow(rep(centre(b_x, b_w), 2), c(low_h + 0.8, top_y - 1), linewidth = 0.9, length = 2.4),
  put_arrow(c(centre(d_x, d_w), centre(d_x, d_w), centre(a_x, a_w), centre(a_x, a_w)),
            c(top_y + top_h + 0.6, lane, lane, top_y + top_h + 0.6), linewidth = 0.9, length = 2.4),
  note(c(50, 110), c(mid, out_y) + 2.8, c("Sequence", "Images"), colour = ink),
  note(centre(b_x, b_w) + 3, (low_h + loop_y) / 2, "Tissue and fields", hjust = 0, colour = ink),
  rich(80, lane + 2.8, "**The MR Loop**: each round aims for a higher score", size = base),
  put_arrow(rep(out_x, 2), c(top_y - 0.6, low_h + 0.6), linewidth = 0.9, length = 2.4),
  note(out_x + 3, (low_h + loop_y) / 2, "Best designs", hjust = 0, colour = ink),
  put_box(real_x, 0.5, 159.5 - real_x, low_h - 0.5, colour = "gray70", linewidth = 0.8),
  rich(real_x + 3, low_h - 4.5, panel("E", "Real MR scanner"), size = base, hjust = 0),
  note(real_x + 3.4, low_h - 9, "Outside the loop, not yet done", hjust = 0, fontface = "italic"),
  put_circle(out_x, stops[1], 8.5, "white"),
  map(1:6, \(i) put_circle(out_x + vials$x[i], stops[1] + vials$y[i], 1.6, vials$shade[i])),
  real("rat-sagittal-measured", stops[2], 32), real("protocol-1-mp2rage-measured", stops[3], 18.5),
  note(out_x, c(60.8, 39.4, 6), c("Phantom", "Rodent", "Human"), colour = ink))

# The loop itself stands on a gray ground, the brain and the real scanner outside
ground <- put_box(0.5, loop_y, 159, height - loop_y - 0.5, fill = "gray93", colour = NA)
p <- canvas(full_width, height) + ground + panel_a + panel_b + panel_brain + panel_score + round_trip
save_figure(p, "loop", height)
