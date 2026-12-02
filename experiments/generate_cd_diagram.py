from __future__ import annotations

"""Generate a Critical Difference (CD) diagram from the NRMSE benchmark table.

Reads the LaTeX table from the paper, computes average ranks across 35 datasets,
runs the corrected Friedman test, and draws a publication-quality CD diagram
using the Bonferroni-Dunn post-hoc test with VSPYCT-GP as control.
"""

import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import friedmanchisquare, rankdata

# ---------------------------------------------------------------------------
# 1. Parse NRMSE data from the LaTeX table
# ---------------------------------------------------------------------------

TEX_PATH = Path(__file__).resolve().parent.parent / "reports" / "paper" / "experimental_analysis.tex"
OUT_PATH = Path(__file__).resolve().parent.parent / "reports" / "figures" / "cd_diagram.pdf"

METHODS = ["PCT", "PCT-Ens", "SPYCT", "SPYCT-Ens", "VSPYCT", "VSPYCT-GP"]
CONTROL = "VSPYCT-GP"


def parse_nrmse_table(tex_path: Path) -> tuple[list[str], np.ndarray]:
    """Return (dataset_names, nrmse_matrix) from the LaTeX table."""
    text = tex_path.read_text()
    datasets, rows = [], []
    # Match data rows: dataset name & n & d & v1 & v2 & v3 & v4 & v5 & v6 \\
    pattern = re.compile(
        r"^\s*(.+?)\s*&\s*[\d,]+\s*&\s*[\d,]+\s*&\s*"
        r"(.+?)\s*&\s*(.+?)\s*&\s*(.+?)\s*&\s*(.+?)\s*&\s*(.+?)\s*&\s*(.+?)\s*\\\\",
    )
    for line in text.splitlines():
        m = pattern.match(line)
        if m:
            name = m.group(1).replace("\\_", "_").strip()
            vals = []
            for g in range(2, 8):
                cell = m.group(g).strip()
                # Strip \textbf{...}
                cell = re.sub(r"\\textbf\{(.+?)\}", r"\1", cell)
                vals.append(float(cell))
            datasets.append(name)
            rows.append(vals)
    return datasets, np.array(rows)


# ---------------------------------------------------------------------------
# 2. Compute ranks and run statistical tests
# ---------------------------------------------------------------------------

# Bonferroni-Dunn critical values q_alpha for k-1 comparisons at alpha=0.05.
# Source: Demsar (2006), Table 5 — upper quantiles of the Studentized range.
# Key: number_of_comparisons -> q_alpha
BONFERRONI_DUNN_Q = {
    1: 2.241, 2: 2.498, 3: 2.668, 4: 2.798, 5: 2.904,
    6: 2.993, 7: 3.069, 8: 3.135, 9: 3.193,
}


def compute_ranks(nrmse: np.ndarray) -> np.ndarray:
    """Rank methods per dataset (1=best, average ties)."""
    return np.array([rankdata(row, method="average") for row in nrmse])


def friedman_test(nrmse: np.ndarray):
    """Run corrected Friedman test. Returns (chi2, p-value)."""
    cols = [nrmse[:, j] for j in range(nrmse.shape[1])]
    return friedmanchisquare(*cols)


def bonferroni_dunn_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Compute the Critical Difference for the Bonferroni-Dunn test."""
    num_comparisons = k - 1
    q = BONFERRONI_DUNN_Q[num_comparisons]
    return q * np.sqrt(k * (k + 1) / (6 * n))


# ---------------------------------------------------------------------------
# 3. Draw the CD diagram
# ---------------------------------------------------------------------------


def draw_cd_diagram(
    avg_ranks: dict[str, float],
    cd: float,
    control: str,
    out_path: Path,
):
    """Draw a publication-quality Critical Difference diagram."""
    matplotlib.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 10,
    })

    k = len(avg_ranks)
    # Sort methods by average rank (best first)
    sorted_methods = sorted(avg_ranks.items(), key=lambda x: x[1])
    names = [m for m, _ in sorted_methods]
    ranks = [r for _, r in sorted_methods]

    low_rank, high_rank = 1, k
    rank_range = high_rank - low_rank

    # --- Layout parameters (all in axis coordinates) ---
    fig_w, fig_h = 5.5, 2.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Axis line vertical position
    axis_y = 0.45
    # Margins for rank axis (fraction of figure width)
    margin_l, margin_r = 0.12, 0.12
    axis_left = margin_l
    axis_right = 1 - margin_r
    axis_span = axis_right - axis_left

    def rank_to_x(r):
        return axis_left + (r - low_rank) / rank_range * axis_span

    # Draw horizontal axis line
    ax.plot(
        [rank_to_x(low_rank), rank_to_x(high_rank)],
        [axis_y, axis_y],
        color="black", linewidth=1.0, clip_on=False,
    )
    # Tick marks and labels
    for tick in range(low_rank, high_rank + 1):
        x = rank_to_x(tick)
        ax.plot([x, x], [axis_y - 0.02, axis_y + 0.02], color="black", linewidth=0.8, clip_on=False)
        ax.text(x, axis_y + 0.04, str(tick), ha="center", va="bottom", fontsize=8)

    # --- Place method names: split into left group (best) and right group (worst) ---
    n_left = (k + 1) // 2  # more on the left if odd
    left_group = sorted_methods[:n_left]   # best ranks -> left side, labels above-left
    right_group = sorted_methods[n_left:]  # worst ranks -> right side, labels above-right

    label_y_start = 0.92
    label_spacing = 0.12

    def draw_label(name, rank, label_x, label_y, ha):
        """Draw a method label with a right-angle connector to the axis."""
        rx = rank_to_x(rank)
        is_control = name == control
        weight = "bold" if is_control else "normal"
        color = "C0" if is_control else "black"

        ax.text(
            label_x, label_y, name.replace("_", r"\_"),
            ha=ha, va="center", fontsize=9, fontweight=weight, color=color,
            clip_on=False,
        )
        # Connector: horizontal from label to rank x, then vertical down to axis
        # Horizontal segment
        if ha == "right":
            line_start_x = label_x + 0.005
        else:
            line_start_x = label_x - 0.005
        ax.plot(
            [line_start_x, rx], [label_y, label_y],
            color="gray", linewidth=0.6, clip_on=False,
        )
        # Vertical segment
        ax.plot(
            [rx, rx], [label_y, axis_y],
            color="gray", linewidth=0.6, clip_on=False,
        )
        # Dot on axis
        ax.plot(rx, axis_y, "o", color=color if is_control else "gray", markersize=3, clip_on=False)

    # Left group: labels right-aligned, stacked from top
    for i, (name, rank) in enumerate(left_group):
        label_y = label_y_start - i * label_spacing
        draw_label(name, rank, axis_left - 0.01, label_y, ha="right")

    # Right group: labels left-aligned, stacked from top
    for i, (name, rank) in enumerate(right_group):
        label_y = label_y_start - i * label_spacing
        draw_label(name, rank, axis_right + 0.01, label_y, ha="left")

    # --- CD bar below the axis ---
    cd_bar_y = axis_y - 0.12
    cd_x_start = rank_to_x(low_rank)
    cd_x_end = rank_to_x(low_rank + cd)
    ax.plot(
        [cd_x_start, cd_x_end], [cd_bar_y, cd_bar_y],
        color="black", linewidth=1.5, clip_on=False,
    )
    # End caps
    cap_h = 0.02
    for x in [cd_x_start, cd_x_end]:
        ax.plot([x, x], [cd_bar_y - cap_h, cd_bar_y + cap_h], color="black", linewidth=1.5, clip_on=False)
    ax.text(
        (cd_x_start + cd_x_end) / 2, cd_bar_y - 0.06,
        f"CD = {cd:.2f}",
        ha="center", va="top", fontsize=8, clip_on=False,
    )

    # --- Bars connecting methods not significantly different from control ---
    control_rank = avg_ranks[control]
    nonsig = [name for name, r in sorted_methods if abs(r - control_rank) < cd and name != control]

    if nonsig:
        # Draw a thick bar spanning from control to the furthest non-significant method
        connected = [control] + nonsig
        connected_ranks = [avg_ranks[m] for m in connected]
        bar_y = axis_y - 0.05
        ax.plot(
            [rank_to_x(min(connected_ranks)), rank_to_x(max(connected_ranks))],
            [bar_y, bar_y],
            color="black", linewidth=2.5, solid_capstyle="round", clip_on=False,
        )

    # --- Also draw bars for other cliques (groups of methods not differing from each other) ---
    # For completeness, check if there are non-control cliques (e.g., worst methods forming a group)
    # We focus on control-based Bonferroni-Dunn, so only the control bar is drawn.

    # Clean up axes
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved CD diagram to {out_path}")


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------

def main():
    datasets, nrmse = parse_nrmse_table(TEX_PATH)
    n_datasets, k = nrmse.shape
    print(f"Parsed {n_datasets} datasets, {k} methods: {METHODS}")

    # Ranks
    rank_matrix = compute_ranks(nrmse)
    avg_ranks = {m: rank_matrix[:, j].mean() for j, m in enumerate(METHODS)}

    print("\nAverage ranks:")
    for m, r in sorted(avg_ranks.items(), key=lambda x: x[1]):
        marker = " <-- control" if m == CONTROL else ""
        print(f"  {m:15s}  {r:.3f}{marker}")

    # Friedman test
    chi2, p_value = friedman_test(nrmse)
    print(f"\nFriedman test: chi2 = {chi2:.2f}, p = {p_value:.2e}")
    if p_value < 0.05:
        print("  -> Reject H0: significant differences exist among methods.")
    else:
        print("  -> Fail to reject H0.")

    # Critical Difference
    cd = bonferroni_dunn_cd(k, n_datasets)
    print(f"\nBonferroni-Dunn CD (alpha=0.05): {cd:.3f}")

    # Significance from control
    control_rank = avg_ranks[CONTROL]
    print(f"\nDifferences from {CONTROL} (rank {control_rank:.3f}):")
    for m, r in sorted(avg_ranks.items(), key=lambda x: x[1]):
        if m == CONTROL:
            continue
        diff = abs(r - control_rank)
        sig = "SIGNIFICANT" if diff >= cd else "not significant"
        print(f"  {m:15s}  diff = {diff:.3f}  ({sig})")

    # Draw diagram
    draw_cd_diagram(avg_ranks, cd, CONTROL, OUT_PATH)


if __name__ == "__main__":
    main()
