# House style and helpers of every figure in this paper. tools/figures.R loads
# this file and then runs figures/fig-<name>.R, from the root of the paper.
# Same style as the epiplexity paper: theme_classic, Okabe-Ito colours, bold
# facet strips, direct labels where they fit and a legend below the panels
# where they do not.

suppressPackageStartupMessages({
  library(tidyverse)
  library(patchwork)
  library(ggtext)
})

# ---- Colours: one meaning each, in every figure --------------------------------
okabe <- c(orange = "#E69F00", skyblue = "#56B4E9", green = "#009E73",
           blue = "#0072B2", vermilion = "#D55E00", purple = "#CC79A7")
ink   <- "gray15"                # measurements and text
quiet <- "gray45"                # axis titles and notes
faint <- "gray85"                # guides
col_vlab  <- okabe[["blue"]]     # vlab, and predictions made with it
col_alt   <- okabe[["orange"]]   # a second model, grid or map
col_wrong <- okabe[["vermilion"]] # errors, limits and rejected outcomes
col_program <- c("vlab" = okabe[["blue"]], "KomaMRI.jl" = okabe[["orange"]],
                 "JEMRIS" = okabe[["green"]], "MRzero" = okabe[["purple"]])

# Colour maps of the images. tools/render_*.py stores every image in gray, and
# put_image() colours it here. Differences run from blue (too low) through white
# to vermilion (too high). A field runs from dark to light blue.
ramp <- function(...) colorRampPalette(c(...), space = "Lab")(256)
map_gray <- c("black", "white")
# Pale around zero, so that small differences and noise do not stand out.
map_diff <- ramp("#00304D", okabe[["blue"]], "#3C94C8", "#8CC3E2", "#CFE4F1", "#F7F7F7",
                 "#FBDCC8", "#F2B185", "#E37D35", okabe[["vermilion"]], "#6B2A00")
map_field <- ramp("#00263D", okabe[["blue"]], "#E6F2FA")

# ---- Type ----------------------------------------------------------------------
full_width <- 160                # mm, the text block; figures are never rescaled
base <- 8.5                      # pt
small <- 7.5                     # pt, the smallest size in use
pt <- function(size) size / .pt  # pt to the mm that geom_text() expects

theme_paper <- function() {
  theme_classic(base_size = base, base_family = "Helvetica") +
    theme(
      text = element_text(colour = ink),
      axis.text = element_text(size = small, colour = "gray25"),
      axis.title.x = element_markdown(size = base, colour = quiet, margin = margin(t = 4)),
      axis.title.y = element_markdown(size = base, colour = quiet, margin = margin(r = 4)),
      axis.line = element_line(linewidth = 0.35, colour = ink),
      axis.ticks = element_line(linewidth = 0.35, colour = ink),
      plot.title = element_markdown(size = base, margin = margin(b = 6)),
      plot.title.position = "plot",
      plot.margin = margin(3, 5, 3, 3),
      strip.background = element_blank(),
      strip.text = element_markdown(size = base, face = "bold", colour = ink),
      legend.position = "bottom",
      legend.title = element_blank(),
      legend.text = element_markdown(size = small, colour = ink),
      legend.key.size = unit(4, "mm"),
      legend.key.spacing.x = unit(3, "mm"),
      legend.key.spacing.y = unit(0.5, "mm"),
      legend.margin = margin(0, 0, 0, 0),
      legend.box.spacing = unit(2, "mm"))
}
theme_set(theme_paper())

# Rows of named items: no line or ticks beside the names
theme_rows <- function() {
  theme(axis.line.y = element_blank(), axis.ticks.y = element_blank(),
        axis.text.y = element_markdown(size = small, colour = ink, lineheight = 1.2))
}

# gridtext drops ordinary spaces after a bold run, but keeps an en space
panel <- function(tag, title = "") sprintf("**%s**\u2002%s", tag, title)
# The name vlab in the font of the main text. Menlo looks larger than Helvetica.
mono <- function(x, size = small) {
  str_replace_all(x, "vlab", sprintf("<span style='font-family:Menlo;font-size:%.1fpt'>vlab</span>", 0.95 * size))
}
note <- function(x, y, label, size = small, colour = quiet, ...) {
  annotate("text", x = x, y = y, label = label, size = pt(size), colour = colour,
           family = "Helvetica", lineheight = 1, ...)
}
rich <- function(x, y, label, size = small, colour = ink, fill = NA, ...) {
  annotate("richtext", x = x, y = y, label = label, size = pt(size), colour = colour,
           family = "Helvetica", fill = fill, label.colour = NA, lineheight = 1.15,
           label.padding = unit(1, "pt"), ...)
}

# ---- Numbers -------------------------------------------------------------------
number <- function(x) {
  out <- str_replace(format(x, trim = TRUE, drop0trailing = TRUE, big.mark = "\u00a0",
                            scientific = FALSE), "^-", "\u2212")
  replace(out, is.na(x), "")
}
percent <- function(x) {         # from a fraction, each tick at its own precision
  ifelse(is.na(x), "", paste0(map_chr(100 * x, \(v) number(signif(v, 3))), "%"))
}
degrees <- function(x) paste0(number(x), "\u00b0")

read_data <- function(name) {
  read_csv(file.path("data", name), show_col_types = FALSE, na = c("", "NA", "nan"))
}

# ---- Drawings and images on a canvas whose unit is 1 mm ------------------------
canvas <- function(width, height) {
  ggplot() +
    coord_cartesian(xlim = c(0, width), ylim = c(0, height), expand = FALSE, clip = "off") +
    theme_void(base_size = base, base_family = "Helvetica") +
    theme(plot.margin = margin(0, 0, 0, 0))
}
image_height <- function(name, width) {
  size <- dim(png::readPNG(file.path("data", paste0("img-", name, ".png"))))
  width * size[1] / size[2]
}
# The PDF device of Quartz draws every raster upside down (R 4.6.1), so it gets
# the rows in reverse. tools/build.py checks the result on a small test image.
on_quartz <- Sys.info()[["sysname"]] == "Darwin"
upright <- function(picture) {
  if (!on_quartz) return(picture)
  rows <- rev(seq_len(dim(picture)[1]))
  if (length(dim(picture)) == 3) picture[rows, , , drop = FALSE] else picture[rows, , drop = FALSE]
}
put_raster <- function(picture, x, y, width, height) {
  annotation_raster(upright(picture), x, x + width, y, y + height, interpolate = TRUE)
}
# Images finer than print can show (over 400 pixels per inch) are averaged in
# blocks of two by two: the rat images hold four pixels per voxel per direction.
halved <- function(picture) {
  rows <- 2 * seq_len(dim(picture)[1] %/% 2); columns <- 2 * seq_len(dim(picture)[2] %/% 2)
  (picture[rows, columns, ] + picture[rows - 1, columns, ] + picture[rows, columns - 1, ] +
     picture[rows - 1, columns - 1, ]) / 4
}
tinted <- function(picture, map) {   # gray and opacity to colour and opacity
  colour <- t(col2rgb(map))[1 + round(picture[, , 1] * (length(map) - 1)), ] / 255
  array(c(colour, picture[, , dim(picture)[3]]), c(dim(picture)[1:2], 4))
}
put_image <- function(name, x, y, width, map = NULL) {   # x, y: lower left corner
  picture <- png::readPNG(file.path("data", paste0("img-", name, ".png")))
  if (!is.null(map)) picture <- tinted(picture, map)
  if (length(dim(picture)) == 3 && dim(picture)[2] / width * 25.4 > 400) picture <- halved(picture)
  put_raster(picture, x, y, width, image_height(name, width))
}
put_box <- function(x, y, width, height, fill = "white", colour = "gray55",
                    linewidth = 0.8, linetype = 1, radius = 1.2) {
  annotation_custom(
    grid::roundrectGrob(r = unit(radius, "mm"),
                        gp = grid::gpar(fill = fill, col = colour, lwd = linewidth,
                                        lty = linetype)),
    x, x + width, y, y + height)
}
put_bar <- function(x, y, width, colours, labels, at = seq(0, 1, length.out = length(labels)),
                    height = 2.2) {
  strip <- matrix(colorRampPalette(colours)(256), nrow = 1)
  list(annotation_raster(strip, x, x + width, y, y + height, interpolate = TRUE),
       annotate("rect", xmin = x, xmax = x + width, ymin = y, ymax = y + height,
                fill = NA, colour = "gray55", linewidth = 0.2),
       note(x + at * width, y - 0.9, labels, vjust = 1, colour = "gray25"))
}
head_closed <- function(length = 1.8) arrow(length = unit(length, "mm"), type = "closed", angle = 22)
put_arrow <- function(x, y, colour = "gray45", linewidth = 0.5, length = 1.8, linetype = 1) {
  annotate("path", x = x, y = y, colour = colour, linewidth = linewidth, linejoin = "mitre",
           linetype = linetype, arrow = head_closed(length))
}

# ---- Output --------------------------------------------------------------------
# Quartz embeds its fonts and draws Greek letters. Base cairo needs XQuartz on
# macOS, so it only serves other systems.
save_figure <- function(plot, name, height, width = full_width) {
  dir.create(file.path("build", "figures"), recursive = TRUE, showWarnings = FALSE)
  file <- file.path("build", "figures", paste0("fig-", name, ".pdf"))
  inch <- c(width, height) / 25.4
  if (on_quartz) {
    grDevices::quartz(type = "pdf", file = file, width = inch[1], height = inch[2],
                      family = "Helvetica", bg = "white")
  } else {
    grDevices::cairo_pdf(file, width = inch[1], height = inch[2], family = "Helvetica")
  }
  on.exit(grDevices::dev.off())
  print(plot)
  invisible(file)
}
