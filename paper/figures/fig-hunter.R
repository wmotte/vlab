# The differential fuzzer. Schematic: the design grammar, the 2% threshold and
# the share of moving spins are taken from the text. Nothing is computed.
w <- 42; h <- 17
stage <- function(x, y, title, text, ...) {
  list(put_box(x, y, w, h, ...),
       rich(x + w / 2, y + h - 4.2, sprintf("**%s**", mono(title, base)), size = base),
       note(x + w / 2, y + 5.8, text))
}
x <- c(1, 59, 117)
high <- c(55, 33); mid <- 44; low <- 1
p <- canvas(full_width, high[1] + h + 1) +
  stage(x[1], mid, "Generator", "pulses, gradients, readouts,\nmoving spins in 4 of 10") +
  stage(x[2], high[1], "vlab", "adaptive spin sampling", fill = "#EEF5FA", colour = col_vlab,
        linewidth = 1.2) +
  stage(x[2], high[2], "Reference", "random spins,\nstandard error") +
  stage(x[3], mid, "Comparison", "after one phase fit,\nweighted by noise") +
  stage(x[2], low, "Population", "keep and mutate the\nlargest disagreements") +
  stage(x[3], low, "Review", "replay the sequence and\nretain it as a test", fill = "#FBEFE6",
        colour = col_wrong, linewidth = 1.2)
split <- mean(c(x[1] + w, x[2])); join <- mean(c(x[2] + w, x[3]))
for (y in high + h / 2) {
  p <- p + put_arrow(c(x[1] + w, split, split, x[2]), c(mid + h / 2, mid + h / 2, y, y)) +
    annotate("path", x = c(x[2] + w, join, join), y = c(y, y, mid + h / 2), colour = "gray45",
             linewidth = 0.5)
}
fork <- 25
p <- p +
  put_arrow(c(join, x[3]), rep(mid + h / 2, 2)) +
  put_arrow(rep(x[3] + w / 2 + 8, 2), c(mid, low + h)) +
  put_arrow(c(x[3] + w / 2 - 8, x[3] + w / 2 - 8, x[2] + w / 2, x[2] + w / 2),
            c(mid, fork, fork, low + h)) +
  put_arrow(c(x[2], x[1] + w / 2, x[1] + w / 2), c(low + h / 2, low + h / 2, mid)) +
  note(x[3] + w / 2 + 9.5, 31, "above 2%\nafter 3 SE", hjust = 0) +
  note(join + 3, fork + 2.2, "all, ranked", hjust = 0.5) +
  note(x[1] + w / 2 + 2, low + h / 2 + 2.2, "next generation", hjust = 0)
save_figure(p, "hunter", high[1] + h + 1)
