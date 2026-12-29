# The decision path of the simulator before it gives an answer. Schematic,
# drawn from the rules in the text. No numbers are computed here.
w <- 58; h <- 13
x <- c(4, 98)                    # left edge of the two columns
y <- c(74, 50, 26, 1)            # lower edge of the four rows
step <- function(col, row, text, ...) {
  list(put_box(x[col], y[row], w, h, ...), rich(x[col] + w / 2, y[row] + h / 2, text))
}
mid <- x + w / 2
p <- canvas(full_width, y[1] + h + 1) +
  step(1, 1, "Check spatial dephasing,<br>sample the frequency spread") +
  step(1, 2, "**Frequency contribution and<br>shift response both \u2264 2%?**", fill = "gray95") +
  step(2, 2, "One frequency per spin<br>for a non-zero spread") +
  step(1, 3, "**All grids agree within 1%<br>for every echo?**", fill = "gray95") +
  step(2, 3, "Finer grids, up to 65\u00a0536 spins, then<br>up to 1\u00a0048\u00a0576 while the runs converge") +
  step(1, 4, "**Signal**: mean of the first two<br>estimates and largest discrepancy", fill = "#EEF5FA",
       colour = col_vlab, linewidth = 1.2) +
  step(2, 4, "**No signal**: reported<br>as unresolved", fill = "#FBEFE6", colour = col_wrong,
       linewidth = 1.2) +
  put_arrow(rep(mid[1], 2), c(y[1], y[2] + h)) +
  put_arrow(c(x[1] + w, x[2]), rep(y[2] + h / 2, 2)) +
  put_arrow(rep(mid[1], 2), c(y[2], y[3] + h)) +
  put_arrow(c(mid[2], mid[2], mid[1] + 12, mid[1] + 12),
            c(y[2], y[2] - 5.5, y[2] - 5.5, y[3] + h)) +
  put_arrow(c(x[1] + w, x[2]), rep(y[3] + h / 2 + 2.5, 2)) +
  put_arrow(c(x[2], x[1] + w), rep(y[3] + h / 2 - 2.5, 2)) +
  put_arrow(rep(mid[1], 2), c(y[3], y[4] + h)) +
  put_arrow(rep(mid[2], 2), c(y[3], y[4] + h)) +
  note(80, y[2] + h / 2 + 2, "no") + note(80, y[3] + h / 2 + 4.5, "no") +
  note(80, y[3] + h / 2 - 4.5, "compare again") +
  note(mid[1] - 1.5, c(y[2] - 5.5, y[3] - 6), "yes", hjust = 1) +
  note(mid[2] + 1.5, y[3] - 6, "runs stop converging", hjust = 0)
save_figure(p, "escalation", y[1] + h + 1)
