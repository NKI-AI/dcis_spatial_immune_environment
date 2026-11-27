from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from dcis_spatial.analysis.labels import display as _display
from dcis_spatial.analysis.labels import forest_display as _forest_display
from dcis_spatial.analysis.labels import remap_strat_values as _remap_strat_values

# Colorblind-safe two-color palette (Paul Tol "muted")
_CB_BLUE = "#88CCEE"
_CB_YELLOW = "#DDCC77"


def _darken(color: str, factor: float = 0.5) -> str:
    """Return a darkened version of a hex color (factor=0 → black, factor=1 → original)."""
    r, g, b = mcolors.to_rgb(color)
    return mcolors.to_hex((r * factor, g * factor, b * factor))


def _draw_violin(
    ax: plt.Axes,
    data: np.ndarray,
    y_pos: float,
    color: str,
    hatch: str = "",
    width: float = 0.25,
    alpha: float = 0.45,
    n_points: int = 200,
    log_scale: bool = False,
) -> None:
    """Draw a single horizontal violin using a manually evaluated KDE, giving pointed ends."""
    if len(data) < 3:
        return
    # Compute KDE in log space when log_scale so the shape reflects the log distribution
    fit_data = np.log(data[data > 0]) if log_scale else data
    kde = stats.gaussian_kde(fit_data)
    bw = kde.factor * fit_data.std()
    xs_fit = np.linspace(fit_data.min() - 2 * bw, fit_data.max() + 2 * bw, n_points)
    dens = kde(xs_fit)
    dens_norm = dens / dens.max() * (width / 2)
    xs_plot = np.exp(xs_fit) if log_scale else xs_fit

    ax.fill_between(
        xs_plot,
        y_pos - dens_norm,
        y_pos + dens_norm,
        color=color,
        alpha=alpha,
        edgecolor=_darken(color, 0.6),
        linewidth=0.8,
        hatch=hatch if hatch else None,
    )
    median = np.median(fit_data)
    med_dens = float(kde(np.array([median]))[0]) / dens.max() * (width / 2)
    med_plot = float(np.exp(median)) if log_scale else float(median)
    ax.plot(
        [med_plot, med_plot],
        [y_pos - med_dens, y_pos + med_dens],
        color="darkred",
        linewidth=1.5,
        zorder=3,
    )


_HIGH_RISK_LABELS = {
    "ER negative",
    "HER2 positive",
    "Grade 3",
    "Case",
    "Recurrence",
    "Recurrence within 5y",
    "Recurrence\nwithin 5y",
}
_CB_CORR_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "cb_diverging", [_CB_BLUE, "white", _CB_YELLOW]
)

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 16,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "legend.framealpha": 0.4,
        "figure.titlesize": 17,
        "figure.titleweight": "bold",
    }
)


def _is_high_risk(group) -> bool:
    return group in _HIGH_RISK_LABELS


def _group_color(group) -> str:
    """High-risk groups (e.g. HER2 positive, Grade 3, Case) yellow, their references blue."""
    return _CB_YELLOW if _is_high_risk(group) else _CB_BLUE


def _group_linestyle(group) -> str:
    return "--" if _is_high_risk(group) else "-"


def _scatter_box(
    ax,
    plot_data: list,
    y_positions: list,
    groups: list,
    violin: bool = False,
    log_scale: bool = False,
    cap: float | None = None,
) -> None:
    """Horizontal jittered scatter + box plot (or violin), one row per group.

    `groups[i]` styles the i-th entry of `plot_data`. Values at or above `cap`
    (display winsorization) are drawn as right-pointing triangles.
    """
    colors = [_group_color(v) for v in groups]
    hatches = ["///" if _is_high_risk(v) else "" for v in groups]
    rng = np.random.default_rng(3)
    for idx, (y_pos, x_vals) in enumerate(zip(y_positions, plot_data)):
        x_vals = np.asarray(x_vals)
        y_vals = rng.normal(y_pos, 0.05, size=len(x_vals))
        capped = x_vals >= cap if cap is not None else np.zeros(len(x_vals), dtype=bool)
        style = {
            "color": colors[idx],
            "edgecolors": _darken(colors[idx], 0.5),
            "linewidths": 0.3,
        }
        ax.scatter(x_vals[~capped], y_vals[~capped], alpha=0.25, s=20, **style)
        ax.scatter(x_vals[capped], y_vals[capped], alpha=0.6, s=24, marker=">", **style)
    if violin:
        for idx, (y_pos, x_vals) in enumerate(zip(y_positions, plot_data)):
            _draw_violin(
                ax,
                np.asarray(x_vals),
                y_pos,
                color=colors[idx],
                hatch=hatches[idx],
                log_scale=log_scale,
            )
        return
    if not plot_data:
        return
    bp = ax.boxplot(
        plot_data,
        positions=y_positions,
        widths=0.2,
        patch_artist=True,
        vert=False,
        boxprops={"edgecolor": "black", "linewidth": 1},
        whiskerprops={"color": "black", "linewidth": 1, "alpha": 0.6},
        capprops={"color": "black", "linewidth": 1, "alpha": 0.6},
        medianprops={"color": "darkred", "linewidth": 1.5},
        showfliers=False,  # every patient is already drawn as a point
    )
    for box_idx, box in enumerate(bp["boxes"]):
        if box_idx < len(colors):
            box.set_facecolor(colors[box_idx])
            box.set_alpha(0.8)
            box.set_hatch(hatches[box_idx])


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "pearson",
) -> tuple[plt.Figure, plt.Axes]:
    """Lower-triangle correlation heatmap of `columns` (all numeric columns if None)."""
    cmap = _CB_CORR_CMAP
    # Select columns to use
    if columns is None:
        # Use all numeric columns if not specified
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        # Validate that columns exist and are numeric
        missing_cols = [c for c in columns if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Columns not found in dataframe: {missing_cols}")

        # Filter to numeric columns only
        numeric_cols = df[columns].select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) != len(columns):
            non_numeric = [c for c in columns if c not in numeric_cols]
            print(f"Warning: Skipping non-numeric columns: {non_numeric}")
        columns = numeric_cols

    if len(columns) < 2:
        raise ValueError("Need at least 2 numeric columns to compute correlations")

    cbar_label = f"{method.capitalize()} Correlation"

    # Compute correlation matrix
    corr_matrix = df[columns].corr(method=method)

    size = max(6, len(columns) * 0.8)
    fig, ax = plt.subplots(figsize=(size, size))

    # Mask the upper triangle (keep the diagonal)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    # Create heatmap
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap=cmap,
        center=0,  # Center colormap at 0 for symmetric effect size representation
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": cbar_label, "shrink": 0.8},
        annot=True,
        fmt=".2f",
        ax=ax,
        annot_kws={"size": 12},
    )

    # Styling
    ax.set_title(
        f"Correlation Matrix ({method.capitalize()})",
        fontsize=16,
        fontweight="bold",
        pad=15,
    )

    # Rotate labels for better readability
    plt.xticks(rotation=45, ha="right", fontsize=12)
    plt.yticks(rotation=0, fontsize=12)

    plt.tight_layout()
    return fig, ax


def kruskal_p(groups: list) -> float | None:
    """Kruskal-Wallis p-value across groups (NaNs dropped); None if not computable."""
    groups = [np.asarray(g)[~np.isnan(np.asarray(g))] for g in groups]
    if len(groups) < 2 or any(len(g) == 0 for g in groups):
        return None
    try:
        return stats.kruskal(*groups).pvalue
    except ValueError:
        return None


def _format_p(p: float) -> str:
    """Exact p-value text: 'p < 0.001', 'p = 0.004', 'p = 0.43'."""
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def _annotate_p_bracket(ax, p: float, y_positions: list) -> None:
    """Bracket joining the outermost group rows at the right edge, labelled with the exact p."""
    trans = ax.get_yaxis_transform()  # x in axes coords, y in data coords
    y0, y1 = min(y_positions), max(y_positions)
    x, tick = 0.985, 0.012
    ax.plot(
        [x - tick, x, x, x - tick],
        [y0, y0, y1, y1],
        transform=trans,
        color="black",
        lw=0.8,
        clip_on=False,
    )
    ax.text(
        x - tick - 0.008,
        (y0 + y1) / 2,
        _format_p(p),
        transform=trans,
        fontsize=11,
        ha="right",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.5},
    )


def plot_distributions_by_labels(
    df: pd.DataFrame,
    transform_columns: list[str],
    label_columns: list[str],
    log_scale: bool = False,
    transpose: bool = False,
    title: str | None = None,
    violin: bool = False,
):
    """Grid of scatter + box (or violin) plots of each value column per group of each label column,
    annotated with the exact Kruskal-Wallis p-value."""
    row_items = transform_columns if transpose else label_columns
    col_items = label_columns if transpose else transform_columns

    n_rows, n_cols = len(row_items), len(col_items)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.5 * n_cols, 3 * n_rows + 0.75),
        squeeze=False,
        constrained_layout=True,
    )

    # Precompute x-axis ranges per transform column. Display only: values are
    # winsorized at the 97.5th percentile for the scatter/box rendering below
    # (col_caps), but statistical tests still run on the untouched data in `df`.
    col_ranges = {}
    col_caps: dict[str, float | None] = {}
    for col in transform_columns:
        data = df[col].dropna() if col in df.columns else pd.Series([], dtype=float)
        if len(data) == 0:
            col_ranges[col] = (0.1, 10) if log_scale else (0, 1)
            col_caps[col] = None
            continue
        cap = data.quantile(0.975)
        col_caps[col] = cap
        data = data.clip(upper=cap)
        if log_scale:
            # extra right margin leaves room for the p-value bracket beyond the capped points
            col_ranges[col] = (max(data.min(), 1e-10) / 10**0.1, data.max() * 10**0.25)
        else:
            span = data.max() - data.min()
            col_ranges[col] = (data.min() - 0.05 * span, data.max() + 0.12 * span)

    for row_idx, row_item in enumerate(row_items):
        for col_idx, col_item in enumerate(col_items):
            transform_col, label_col = (row_item, col_item) if transpose else (col_item, row_item)
            ax = axes[row_idx, col_idx]

            label_values = (
                sorted(
                    df[label_col].dropna().unique(),
                    key=lambda v: 1 if v in _HIGH_RISK_LABELS else 0,
                )
                if label_col in df.columns
                else []
            )
            if not label_values:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=12,
                    color="gray",
                )
                ax.set_title(col_item, fontsize=16, pad=8)
                continue

            cap = col_caps.get(transform_col)
            plot_data, y_positions = [], []
            for idx, label_val in enumerate(label_values):
                x_values = df[df[label_col] == label_val][transform_col].dropna()
                if cap is not None:
                    x_values = x_values.clip(upper=cap)
                if len(x_values) > 0:
                    plot_data.append(x_values)
                    y_positions.append(idx * 0.3)

            if not plot_data:
                continue

            _scatter_box(
                ax,
                plot_data,
                y_positions,
                label_values,
                violin=violin,
                log_scale=log_scale,
                cap=cap,
            )

            ax.set_yticks(y_positions)
            ax.set_yticklabels(
                [str(int(v) if isinstance(v, (int, float)) else v) for v in label_values]
            )
            ax.set_ylim(min(y_positions) - 0.25, max(y_positions) + 0.25)
            ax.set_xlim(col_ranges[transform_col])
            if log_scale:
                ax.set_xscale("log")

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(0.5)
            ax.spines["bottom"].set_linewidth(0.5) if row_idx == n_rows - 1 else ax.spines[
                "bottom"
            ].set_visible(False)
            ax.grid(axis="x", alpha=0.2, linestyle="-", linewidth=0.5)
            ax.set_axisbelow(True)  # ← line above

            show_xaxis = (row_idx == n_rows - 1) or transpose
            ax.spines["bottom"].set_linewidth(0.5) if show_xaxis else ax.spines[
                "bottom"
            ].set_visible(False)

            ax.set_ylabel(row_item, fontsize=12) if col_idx == 0 else ax.set_ylabel("")
            if show_xaxis:
                ax.set_xlabel(transform_col, fontsize=12)
                ax.tick_params(axis="x", labelsize=12)
            else:
                ax.set_xticks([])

            if row_idx == 0:
                ax.set_title(col_item, fontsize=16, pad=10)

            # The test uses the unclipped values.
            test_groups = [
                df[df[label_col] == v][transform_col].dropna()
                for v in sorted(df[label_col].dropna().unique())
            ]
            p = kruskal_p([g for g in test_groups if len(g) > 0])
            if len(plot_data) >= 2 and p is not None:
                _annotate_p_bracket(ax, p, y_positions)

    if title:
        fig.suptitle(title, fontsize=17, fontweight="bold")
    return fig, axes


def plot_density_distributions(
    df: pd.DataFrame,
    value_columns: list[str],
    stratify_by: list[str],
    log_scale: bool = False,
    bw_adjust: float = 1.0,
    title: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Empirical PDF (KDE) distributions stacked vertically by variable, stratified by groups.

    Layout: rows = value_columns, columns = stratify_by variables.
    Each cell shows overlapping KDE curves — one per group — with a p-value annotation.

    Kruskal-Wallis significance stars per cell.
    """
    n_rows, n_cols = len(value_columns), len(stratify_by)
    figsize = (4.5 * n_cols, 3 * n_rows + 0.75)

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=figsize, squeeze=False, constrained_layout=True
    )

    for r, val_col in enumerate(value_columns):
        for c, strat_col in enumerate(stratify_by):
            ax = axes[r, c]

            if val_col not in df.columns:
                ax.text(
                    0.5,
                    0.5,
                    f"'{val_col}' not in df",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="gray",
                )
                continue

            if strat_col not in df.columns or strat_col == "all":
                groups = {"all": df[val_col].dropna()}
            else:
                unique_vals = sorted(df[strat_col].dropna().unique())
                groups = {v: df[df[strat_col] == v][val_col].dropna() for v in unique_vals}

            colors = [_group_color(v) for v in groups]
            hatches = ["///" if _is_high_risk(v) else "" for v in groups]
            legend_handles = []
            for (group_val, group_data), color, hatch in zip(groups.items(), colors, hatches):
                if len(group_data) < 2:
                    continue
                label = f"{group_val} (n={len(group_data)})"
                try:
                    sns.kdeplot(
                        data=group_data,
                        ax=ax,
                        color=color,
                        fill=True,
                        alpha=0.2,
                        linewidth=2,
                        label=None,
                        log_scale=log_scale,
                        bw_adjust=bw_adjust,
                    )
                    if hatch and ax.collections:
                        ax.collections[-1].set_hatch(hatch)
                except Exception:
                    ax.hist(group_data, bins=20, color=color, alpha=0.35, density=True)
                import matplotlib.patches as mpatches

                legend_handles.append(
                    mpatches.Patch(
                        facecolor=color, edgecolor="black", hatch=hatch, alpha=0.2, label=label
                    )
                )

            ax.set_xlabel(val_col, fontsize=12)
            ax.set_ylabel("Density" if c == 0 else "", fontsize=12)
            if r == 0:
                ax.set_title(strat_col, fontsize=16)
            legend_handles.sort(
                key=lambda p: 1 if any(h in str(p.get_label()) for h in _HIGH_RISK_LABELS) else 0
            )
            ax.legend(handles=legend_handles, fontsize=12, framealpha=0.4, loc="upper left")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            p = None
            if strat_col in df.columns:
                test_groups = [
                    df[df[strat_col] == v][val_col].dropna()
                    for v in sorted(df[strat_col].dropna().unique())
                ]
                p = kruskal_p([g for g in test_groups if len(g) > 0])
            if p is not None:
                ax.text(
                    0.97,
                    0.95,
                    _format_p(p),
                    transform=ax.transAxes,
                    fontsize=12,
                    ha="right",
                    va="top",
                )

    if title:
        fig.suptitle(title, fontsize=17, fontweight="bold")
    return fig, axes


# =============================================================================
# FOREST PLOT
# =============================================================================

_FOREST_COLOR = "black"


def _forest_pvalue(p_values, var: str) -> float | None:
    """Return the p-value for a variable, or None if unavailable."""
    if p_values is None:
        return None
    try:
        return float(p_values[var])
    except (KeyError, TypeError):
        return None


def _forest_is_sig(p_values, var: str) -> bool:
    """Return True if variable is significant (p < 0.05)."""
    p = _forest_pvalue(p_values, var)
    return p is not None and p < 0.05


def _forest_apply_tick_styles(ax, variables: list[str], p_values) -> None:
    """Bold + tiered significance stars for significant y-tick labels."""
    from dcis_spatial.utils.prediction_models import significance_stars

    labels = []
    for v in variables:
        name = _forest_display(v)
        p = _forest_pvalue(p_values, v)
        stars = significance_stars(p) if p is not None else ""
        labels.append(f"{name} {stars}" if stars else name)
    ax.set_yticklabels(labels, fontsize=12)
    for tick, v in zip(ax.get_yticklabels(), variables):
        tick.set_fontweight("bold" if _forest_is_sig(p_values, v) else "normal")


_DEFAULT_RADIAL_BANDS = [15, 50, 100, 150, 200, 250]  # µm breakpoints


def plot_ripley_radial_focus_combined(
    df: pd.DataFrame, data_desc: dict, stratify_by: list[str] | None = None
) -> plt.Figure:
    """Merged focus figure: one row per clinical variable, columns = radial lymphocyte
    density, Besag's H(r) curve, and Besag's H(r) at a fixed radius — replaces the three
    separate focus PNGs."""
    from dcis_spatial.analysis.preprocessing import (
        _besag_h_raw_cols,
        _build_band_specs,
        _find_h_col,
    )

    strat_vars = (
        [v for v in stratify_by if v in df.columns]
        if stratify_by is not None
        else [v for v in data_desc["models"]["stratification_variables"] if v in df.columns]
    )
    if not strat_vars:
        return plt.figure()

    # --- Column 0 precompute: radial lymphocyte density bands ---
    r = 50
    band_specs = _build_band_specs(_DEFAULT_RADIAL_BANDS)
    count_col_area_map: dict[str, tuple[pd.Series, pd.Series]] = {}
    for lbl, count_key, area_a, area_b in band_specs:
        if count_key in df.columns and area_a in df.columns:
            area = df[area_a] if area_b is None else (df[area_a] - df[area_b])
            count_col_area_map[lbl] = (df[count_key], area)
    has_radial = len(count_col_area_map) >= 2

    def _band_mid(label: str) -> float:
        parts = label.replace(" µm", "").split("–")
        return (float(parts[0]) + float(parts[1])) / 2

    if has_radial:
        density_matrix = np.column_stack(
            [count.values / area.values for count, area in count_col_area_map.values()]
        )
        density_matrix = np.where(np.isfinite(density_matrix), density_matrix, np.nan)
        band_labels = list(count_col_area_map.keys())
        mids = [_band_mid(b) for b in band_labels]
        dens_ref_col = "normalized_by_stroma_count_Lymphocytes"
        overall_density = df[dens_ref_col] if dens_ref_col in df.columns else None

    # --- Column 1 precompute: Besag's H(r) = √(K/π) − r ---
    h_raw_cols, h_radii = _besag_h_raw_cols(df)
    has_h = len(h_raw_cols) >= 2
    if has_h:
        h_radii_arr = np.array(h_radii, dtype=float)
        h_matrix = df[h_raw_cols].values

    # --- Column 2 precompute: Besag's H(r) at a fixed radius ---
    h_col_scalar = _find_h_col(df, r)
    has_k = h_col_scalar is not None
    if has_k:
        k_values = df[h_col_scalar]
        k_cap = k_values.dropna().quantile(0.975) if k_values.notna().any() else None

    df = _remap_strat_values(df, strat_vars)

    n_rows = len(strat_vars)
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 17 * n_rows / 5), squeeze=False)

    def _legend_sort_key(label: str) -> int:
        if any(h in label for h in _HIGH_RISK_LABELS):
            return 1
        elif "(n=" in label:
            return 0
        return 2

    for row_idx, strat_col in enumerate(strat_vars):
        if strat_col not in df.columns:
            for ax in axes[row_idx]:
                ax.axis("off")
            continue
        label_values = sorted(
            df[strat_col].dropna().unique(), key=lambda v: 1 if v in _HIGH_RISK_LABELS else 0
        )
        groups = {v: (df[strat_col] == v).values for v in label_values}

        # --- Col 0: radial density panel ---
        ax = axes[row_idx, 0]
        if has_radial:
            group_handles = []
            for group_val, mask in groups.items():
                n = int(mask.sum())
                if n == 0:
                    continue
                color = _group_color(group_val)
                ls = _group_linestyle(group_val)
                gd = density_matrix[mask]
                mean_d = np.nanmean(gd, axis=0)
                se_d = np.nanstd(gd, axis=0) / np.sqrt(n)
                (line,) = ax.plot(
                    mids,
                    mean_d,
                    color=color,
                    lw=2,
                    linestyle=ls,
                    marker="o",
                    ms=4,
                    label=f"{group_val} (n={n})",
                )
                ax.fill_between(
                    mids, mean_d - 1.96 * se_d, mean_d + 1.96 * se_d, alpha=0.15, color=color
                )
                if overall_density is not None:
                    ax.axhline(
                        np.nanmean(overall_density[mask]), color=color, lw=1, ls="--", alpha=0.6
                    )
                group_handles.append((line, group_val))
            ref_line = ax.plot(
                [], [], color="gray", lw=1, ls="--", alpha=0.6, label="overall density (per group)"
            )[0]
            group_handles.sort(key=lambda x: 1 if x[1] in _HIGH_RISK_LABELS else 0)
            ax.legend(
                handles=[h for h, _ in group_handles] + [ref_line],
                labels=[h.get_label() for h, _ in group_handles] + [ref_line.get_label()],
                fontsize=10,
                loc="upper right",
            )
            ax.set_xticks(mids)
            ax.set_xticklabels(band_labels, rotation=30, ha="right")
            ax.set_ylabel("Lymphocyte density (cells/mm²)")
        else:
            ax.text(
                0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, color="gray"
            )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if row_idx == 0:
            ax.set_title("Radial lymphocyte density", fontsize=16, pad=10)
        if row_idx == n_rows - 1:
            ax.set_xlabel("Distance from cancer cell (µm)")

        # --- Col 1: Besag's H(r) panel ---
        ax = axes[row_idx, 1]
        if has_h:
            for group_val, mask in groups.items():
                group_matrix = h_matrix[mask]
                if group_matrix.shape[0] == 0:
                    continue
                color = _group_color(group_val)
                ls = _group_linestyle(group_val)
                mean_f = np.nanmean(group_matrix, axis=0)
                std_f = np.nanstd(group_matrix, axis=0)
                n = np.sum(~np.isnan(group_matrix), axis=0)
                se = std_f / np.sqrt(n)
                label = f"{group_val} (n={int(n.mean())})"
                ax.scatter(h_radii_arr, mean_f, color=color, s=15, zorder=4, alpha=0.7)
                ax.plot(h_radii_arr, mean_f, color=color, lw=2, linestyle=ls, label=label)
                ax.fill_between(
                    h_radii_arr, mean_f - 1.96 * se, mean_f + 1.96 * se, alpha=0.15, color=color
                )
            ax.axhline(0.0, color="black", lw=1, ls="--")
            handles, labels = ax.get_legend_handles_labels()
            sorted_pairs = sorted(zip(handles, labels), key=lambda x: _legend_sort_key(x[1]))
            legend_loc = "lower left" if "Recurrence" in _display(strat_col) else "upper left"
            ax.legend(
                [h for h, _ in sorted_pairs],
                [lbl for _, lbl in sorted_pairs],
                fontsize=10,
                loc=legend_loc,
            )
            ax.set_ylabel("H(r) = √(K(r)/π) − r")
        else:
            ax.text(
                0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, color="gray"
            )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if row_idx == 0:
            ax.set_title("Besag's H(r)", fontsize=16, pad=10)
        if row_idx == n_rows - 1:
            ax.set_xlabel("r (µm)")

        # --- Col 2: Besag's H(r) panel (fixed radius) ---
        ax = axes[row_idx, 2]
        if has_k:
            plot_data, y_positions, test_groups = [], [], []
            for idx, group_val in enumerate(label_values):
                x_values = k_values[groups[group_val]].dropna()
                if len(x_values) > 0:
                    test_groups.append(x_values)
                    plot_data.append(x_values.clip(upper=k_cap) if k_cap is not None else x_values)
                    y_positions.append(idx * 0.3)
            _scatter_box(ax, plot_data, y_positions, label_values, cap=k_cap)
            if plot_data:
                lo, hi = ax.get_xlim()
                ax.set_xlim(lo, hi + 0.08 * (hi - lo))  # room for the p-value bracket
                ax.set_yticks(y_positions)
                ax.set_yticklabels(
                    [str(int(v) if isinstance(v, (int, float)) else v) for v in label_values]
                )
                ax.set_ylim(min(y_positions) - 0.25, max(y_positions) + 0.25)
                p = kruskal_p(test_groups)  # unclipped values
                if p is not None:
                    _annotate_p_bracket(ax, p, y_positions)
        else:
            ax.text(
                0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, color="gray"
            )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if row_idx == 0:
            ax.set_title("Besag's H(50)", fontsize=16, pad=10)
        if row_idx == n_rows - 1:
            ax.set_xlabel(_display(h_col_scalar) if has_k else f"H({r})")

        axes[row_idx, 0].text(
            -0.38,
            0.5,
            _display(strat_col),
            transform=axes[row_idx, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontweight="bold",
            clip_on=False,
        )

    plt.tight_layout(rect=(0.055, 0, 1, 0.97))
    return fig


def plot_radial_density_aggregate(df: pd.DataFrame, data_desc: dict) -> plt.Figure:
    """Scatter + box plot of aggregate lymphocyte density 0–250 µm."""

    strat_vars = [v for v in data_desc["models"]["stratification_variables"] if v in df.columns]
    dens_col = "density_Lymphocytes_r0_to_250"
    if dens_col not in df.columns or not strat_vars:
        return plt.figure()
    df = _remap_strat_values(df, strat_vars)
    disp_df = df.rename(
        columns={dens_col: _display(dens_col)} | {s: _display(s) for s in strat_vars}
    )
    disp_strat = [_display(s) for s in strat_vars]
    fig, _ = plot_distributions_by_labels(
        disp_df,
        transform_columns=[_display(dens_col)],
        label_columns=disp_strat,
        transpose=True,
        title="Lymphocyte radial density (0–250 µm)",
    )
    return fig


def plot_variable_correlations(df: pd.DataFrame, variables: list[str]) -> plt.Figure:
    """Spearman correlation heatmap of the given variables."""

    cols = [c for c in variables if c in df.columns]
    if len(cols) < 2:
        return plt.figure()
    _df_corr = df[cols].rename(columns={c: _display(c) for c in cols})
    fig, _ = plot_correlation_heatmap(_df_corr, method="spearman")
    return fig


def plot_validation_lymphocytes(df: pd.DataFrame, data_desc: dict) -> plt.Figure:
    """Correlation heatmap of lymphocyte counts vs external TIL measures."""
    from dcis_spatial.analysis.descriptive import _merge_validation_data

    tils = _merge_validation_data(df, data_desc)
    if tils is None:
        return plt.figure()
    lymph_cols = [c for c in ["avgTIL", "lymphocyte_imf", "count_Lymphocytes"] if c in tils.columns]
    if len(lymph_cols) < 2:
        return plt.figure()
    fig, _ = plot_correlation_heatmap(tils, columns=lymph_cols, method="pearson")
    return fig


def plot_imf_vs_he(pairs: pd.DataFrame) -> plt.Figure:
    """IMF vs H&E per patient (rows of `imf_h_validation.compute_imf_pairs`): lymphocyte density
    0–250 µm (log–log) and Besag's H(50). Cases red, controls blue; identity line and an OLS fit
    of IMF on H&E on the plotted scale."""
    from dcis_spatial.analysis.imf_h_validation import DENSITY_COL, H_COL

    panels = [
        ("Lymphocyte density 0–250 µm (cells/mm²)", DENSITY_COL, "density_imf_r0_to_250", True),
        ("Besag's H(50)", H_COL, "H_imf", False),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (title, wcol, icol, log) in zip(axes, panels):
        dd = pairs[[wcol, icol, "case"]].dropna()
        if log:
            dd = dd[(dd[wcol] > 0) & (dd[icol] > 0)]
        pr = stats.pearsonr(dd[wcol], dd[icol])[0]
        sr = stats.spearmanr(dd[wcol], dd[icol])[0]
        tx = np.log10 if log else (lambda v: v)
        slope, icpt = np.polyfit(tx(dd[wcol].to_numpy()), tx(dd[icol].to_numpy()), 1)
        if log:
            eq = f"log10(IMF) = {icpt:.2f} + {slope:.2f}·log10(H&E)"
        else:
            eq = f"IMF = {icpt:.1f} + {slope:.2f}·H&E"
        for case, color, lab in [(0, "tab:blue", "control"), (1, "tab:red", "case")]:
            s_ = dd[dd["case"] == case]
            ax.scatter(
                s_[wcol],
                s_[icol],
                s=22,
                alpha=0.7,
                color=color,
                label=lab,
                edgecolor="white",
                linewidth=0.4,
            )
        lo, hi = min(dd[wcol].min(), dd[icol].min()), max(dd[wcol].max(), dd[icol].max())
        ax.plot([lo, hi], [lo, hi], color="grey", ls="--", lw=0.8, alpha=0.5, label="identity")
        if log:
            xs = np.geomspace(dd[wcol].min(), dd[wcol].max(), 50)
            ys = 10 ** (icpt + slope * np.log10(xs))
        else:
            xs = np.linspace(dd[wcol].min(), dd[wcol].max(), 50)
            ys = icpt + slope * xs
        ax.plot(xs, ys, color="black", lw=1.4, label=f"OLS fit: {eq}")
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        else:
            ax.axhline(0, color="grey", lw=0.5)
            ax.axvline(0, color="grey", lw=0.5)
        ax.set_xlabel(f"H&E (HistoPLUS) — {title}", fontsize=8)
        ax.set_ylabel(f"IMF — {title}", fontsize=8)
        ax.set_title(
            f"{title}\nSpearman ρ = {sr:.2f}, Pearson R = {pr:.2f}, n = {len(dd)}", fontsize=9
        )
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(
        "Multiplex immunofluorescence vs H&E-derived spatial statistics (same tumours)",
        fontsize=10,
    )
    return fig


def plot_validation_cancer(df: pd.DataFrame, data_desc: dict) -> plt.Figure:
    """Correlation heatmap of cancer cell counts vs external IMF measure."""
    from dcis_spatial.analysis.descriptive import _merge_validation_data

    tils = _merge_validation_data(df, data_desc)
    if tils is None:
        return plt.figure()
    cancer_cols = [c for c in ["cancer_imf", "count_Cancer cell"] if c in tils.columns]
    if len(cancer_cols) < 2:
        return plt.figure()
    fig, _ = plot_correlation_heatmap(tils, columns=cancer_cols, method="pearson")
    return fig


def plot_cell_density_kde(
    df: pd.DataFrame, data_desc: dict, stratify_by: list[str] | None = None
) -> plt.Figure:
    """KDE density plot of lymphocyte and cancer cell densities stratified by clinical variables."""
    strat_vars = (
        [v for v in stratify_by if v in df.columns]
        if stratify_by is not None
        else [v for v in data_desc["models"]["stratification_variables"] if v in df.columns]
    )
    cell_cols = [
        c
        for c in [
            "capped_normalized_by_stroma_count_Lymphocytes",
            "capped_normalized_by_stroma_count_Cancer cell",
        ]
        if c in df.columns
    ]
    if not cell_cols or not strat_vars:
        return plt.figure()
    df = _remap_strat_values(df, strat_vars)
    rename = {c: _display(c) for c in cell_cols}
    rename.update({s: _display(s) for s in strat_vars})
    disp_df = df.rename(columns=rename)
    disp_cell_cols = [_display(c) for c in cell_cols]
    disp_strat = [_display(s) for s in strat_vars]
    fig, _ = plot_density_distributions(
        disp_df,
        value_columns=disp_cell_cols,
        stratify_by=disp_strat,
        log_scale=True,
        title="Cancer cell and lymphocyte density",
    )
    return fig


def plot_cell_density_boxes(
    df: pd.DataFrame,
    data_desc: dict,
    stratify_by: list[str] | None = None,
    violin: bool = False,
    transpose: bool = True,
) -> plt.Figure:
    """Scatter + box (or violin) plot of cell densities, stratified by `stratify_by` columns."""
    strat_vars = (
        [v for v in stratify_by if v in df.columns]
        if stratify_by is not None
        else [v for v in data_desc["models"]["stratification_variables"] if v in df.columns]
    )

    cell_cols = [
        c
        for c in [
            "capped_normalized_by_stroma_count_Lymphocytes",
            "capped_normalized_by_stroma_count_Cancer cell",
        ]
        if c in df.columns
    ]
    if not cell_cols or not strat_vars:
        return plt.figure()
    df = _remap_strat_values(df, strat_vars)
    rename = {c: _display(c) for c in cell_cols}
    rename.update({s: _display(s) for s in strat_vars})
    disp_df = df.rename(columns=rename)
    disp_cell_cols = [_display(c) for c in cell_cols]
    disp_strat = [_display(s) for s in strat_vars]
    title = "Cancer cell and lymphocyte density"
    fig, _ = plot_distributions_by_labels(
        disp_df,
        transform_columns=disp_cell_cols,
        label_columns=disp_strat,
        log_scale=True,
        transpose=transpose,
        title=title,
        violin=violin,
    )
    return fig


def plot_forest(
    results: dict,
    title: str,
    out_path: Path | None = None,
    subtitle: str | None = None,
) -> plt.Figure:
    """Forest plot of odds ratios with 95% CIs.

    ``results`` has keys ``input_variables``, ``or_vals``, ``or_lower``, ``or_upper`` and
    ``p_values`` (or ``pvalues``). ``subtitle`` (e.g. "123 cases, 456 controls") is drawn
    smaller beneath ``title``. Points and bars are black; significance is shown on the
    y-tick labels (bold + stars for p < 0.05, see ``_forest_apply_tick_styles``).
    """
    x_label = "Odds Ratio (95% CI)"
    reference_x = 1.0

    from matplotlib.transforms import blended_transform_factory

    from dcis_spatial.utils.io import savefig

    def _set_title(ax, p_title: str | None, p_subtitle: str | None, fontsize: int = 16) -> None:
        if not p_title:
            return
        ax.set_title(p_title, fontsize=fontsize, fontweight="bold", pad=22 if p_subtitle else 6)
        if p_subtitle:
            ax.text(
                0.5,
                1.0,
                p_subtitle,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="normal",
                color="#555555",
            )

    def _draw_panel(ax, m: dict, p_title: str | None = None, p_subtitle: str | None = None) -> None:
        variables = m["input_variables"]
        n_vars = len(variables)
        p_values = m.get("p_values")
        if p_values is None:
            p_values = m.get("pvalues")
        or_v_arr = m["or_vals"].values
        or_lo_arr = m["or_lower"].values
        or_hi_arr = m["or_upper"].values

        y_pos = np.arange(n_vars)
        trans = blended_transform_factory(ax.transAxes, ax.transData)

        for i, (or_v, or_lo, or_hi) in enumerate(zip(or_v_arr, or_lo_arr, or_hi_arr)):
            size = 95 if _forest_is_sig(p_values, variables[i]) else 60
            ax.scatter(or_v, y_pos[i], s=size, color=_FOREST_COLOR, zorder=3, edgecolors="none")
            ax.plot([or_lo, or_hi], [y_pos[i], y_pos[i]], color=_FOREST_COLOR, lw=1.2, zorder=2)
            ax.text(
                1.02,
                y_pos[i],
                f"{or_v:.2f} ({or_lo:.2f}–{or_hi:.2f})",
                transform=trans,
                ha="left",
                va="center",
                fontsize=12,
                clip_on=False,
            )

        ax.axvline(reference_x, color="#888888", ls="--", lw=1.0, alpha=0.6)
        ax.set_ylim(-0.5, n_vars - 0.5)
        ax.set_yticks(y_pos)
        _forest_apply_tick_styles(ax, variables, p_values)
        ax.set_xlabel(x_label, fontsize=12)
        _set_title(ax, p_title, p_subtitle)
        ax.grid(alpha=0.25, axis="x")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    def _fig_height(variables: list[str], base: float) -> float:
        total_lines = sum(_forest_display(v).count("\n") + 1 for v in variables)
        return max(base, total_lines * 0.55 + 1.0)

    variables = results["input_variables"]
    fig, ax = plt.subplots(figsize=(7.5, _fig_height(variables, 1.5)))
    _draw_panel(ax, results)
    _set_title(ax, title, subtitle, fontsize=17)

    plt.tight_layout()
    if out_path is not None:
        savefig(fig, Path(out_path))
    return fig


def plot_lp_by_status(
    df_lp: pd.DataFrame, case_col: str, out_path: Path | None = None
) -> plt.Figure:
    """Violin + strip plot of linear predictor distribution by case/control status."""
    from dcis_spatial.utils.io import savefig

    df_plot = df_lp[["_lp_", case_col]].copy()
    df_plot["Status"] = df_plot[case_col].map({0: "Control", 1: "Case"})

    fig, ax = plt.subplots(figsize=(4, 5))
    sns.violinplot(
        data=df_plot,
        x="Status",
        y="_lp_",
        order=["Control", "Case"],
        inner=None,
        color="#BBDEFB",
        linewidth=1.2,
        ax=ax,
    )
    # seaborn draws the jitter from numpy's global random state
    state = np.random.get_state()
    np.random.seed(3)
    sns.stripplot(
        data=df_plot,
        x="Status",
        y="_lp_",
        order=["Control", "Case"],
        size=3,
        alpha=0.25,
        color="#1565C0",
        jitter=True,
        ax=ax,
    )
    np.random.set_state(state)
    ax.set_xlabel("")
    ax.set_ylabel("Linear predictor (log-odds)", fontsize=12)
    ax.grid(alpha=0.25, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    if out_path is not None:
        savefig(fig, out_path)
    return fig


def plot_concordance_vs_radius(supp_rows: list[dict], out_path: Path | None = None) -> plt.Figure:
    """Conditional concordance [95% CI] of the univariate H(r) models across radii."""
    from dcis_spatial.utils.io import savefig

    if not supp_rows:
        return plt.figure()

    df_s = pd.DataFrame(supp_rows).sort_values("radius")
    radii = df_s["radius"].tolist()

    fig, ax = plt.subplots(figsize=(7, 4))
    color = "#2196F3"
    ax.plot(radii, df_s["concordance"], color=color, lw=2, marker="o", ms=5, label="Full follow-up")
    ax.fill_between(radii, df_s["conc_lower"], df_s["conc_upper"], alpha=0.15, color=color)

    ax.axhline(0.5, color="gray", ls="--", lw=1.5, label="Random (0.5)")
    ax.set_xlabel("Radius r (µm)")
    ax.set_ylabel("Conditional concordance [95% CI]")
    ax.set_title("Univariate H(r) — conditional concordance across radii")
    ax.set_xticks(radii)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    if out_path is not None:
        savefig(fig, out_path)
    return fig


def plot_h_radius_sensitivity_or(supp_rows: list[dict], out_path: Path | None = None) -> plt.Figure:
    """Univariate OR for Besag's H at each sensitivity radius."""
    from dcis_spatial.utils.io import savefig

    df_s = pd.DataFrame(supp_rows).sort_values("radius")
    if df_s.empty:
        return plt.figure()

    fig, ax = plt.subplots(figsize=(7, max(3.5, 0.55 * len(df_s) + 1.5)))
    y_positions = np.arange(len(df_s))
    point_colors = ["#c0392b" if upper < 1.0 else "#2c3e50" for upper in df_s["OR_upper_95"]]
    ax.axvline(1.0, color="grey", ls="--", lw=0.8)
    for i, (_, row) in enumerate(df_s.iterrows()):
        err_lower = row["OR"] - row["OR_lower_95"]
        err_upper = row["OR_upper_95"] - row["OR"]
        ax.errorbar(
            row["OR"],
            i,
            xerr=[[err_lower], [err_upper]],
            fmt="o",
            color=point_colors[i],
            ecolor=point_colors[i],
            markersize=6,
            elinewidth=1.5,
            capsize=3,
        )
        ax.text(
            row["OR_upper_95"] + 0.01,
            i,
            f"{row['OR']:.2f} [{row['OR_lower_95']:.2f}–{row['OR_upper_95']:.2f}]",
            va="center",
            fontsize=12,
        )
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"H({int(r)})" for r in df_s["radius"]])
    ax.set_xlabel("Odds ratio (95% CI)")
    ax.set_title("H radius sensitivity — full follow-up (red = upper CI < 1)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    if out_path is not None:
        savefig(fig, out_path)
    return fig
