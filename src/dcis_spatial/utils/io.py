"""
File-persistence helpers for DCIS spatial cell statistics analysis.

This is the only module in the codebase that writes figures or tables to disk.
Everything else (analysis, plotting, table-building) hands this module already-built
`plt.Figure`/`pd.DataFrame` objects and a destination path.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def savefig(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_csv(df_table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _single_line_labels(df_table).to_csv(path)


def save_md(df_table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df_table = _single_line_labels(df_table)
    if isinstance(df_table.index, pd.MultiIndex):
        # to_markdown() renders a MultiIndex as a single stringified-tuple column
        # (e.g. "('HER2', 'Positive')") instead of one column per level — flatten first.
        df_table = df_table.reset_index()
        path.write_text(df_table.to_markdown(index=False))
    else:
        path.write_text(df_table.to_markdown())


def _one_line(v):
    return v.replace("\n", " ") if isinstance(v, str) else v


def _single_line_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Multi-line labels (made for plots) break Markdown rows and are awkward in CSV."""
    return df.rename(index=_one_line, columns=_one_line).map(_one_line)


def save_table(df_table: pd.DataFrame, base_path: Path) -> None:
    """Save as both CSV (.csv) and Markdown (.md)."""
    save_csv(df_table, base_path.with_suffix(".csv"))
    save_md(df_table, base_path.with_suffix(".md"))


def _esc_tex(s: str) -> str:
    """Escape plain-text unicode/special characters for LaTeX. Does not touch
    '$', '\\', '^', '{', '}', '&' — callers may embed literal LaTeX math in
    values/headers (e.g. "$p$", "McFadden's $R^2$") and it passes through untouched."""
    for ch, rep in [
        ("_", r"\_"),
        ("%", r"\%"),
        ("→", r"$\rightarrow$"),
        ("—", "---"),
        ("–", "--"),
        ("−", "$-$"),
        ("µ", r"$\mu$"),
        ("≥", r"$\geq$"),
        ("≤", r"$\leq$"),
        ("<", r"$<$"),
    ]:
        s = s.replace(ch, rep)
    return s


def save_latex(
    df: pd.DataFrame,
    path: Path,
    column_format: str | None = None,
    show_group_titles: bool = True,
    notes: str | None = None,
) -> None:
    """Render a DataFrame as the *contents* of a booktabs LaTeX tabular — no
    ``\\begin{table}``/caption/label wrapper, so it can be ``\\input`` directly
    into a hand-written table environment.

    This is the single place in the codebase that turns a DataFrame into LaTeX;
    callers do all formatting (rounding, CI strings, significance stars) before
    calling this — every cell, column header, and row label is treated as
    display text and passed through `_esc_tex`.

    If `df.index` is a 2-level MultiIndex (group, label), a `\\midrule` is
    inserted at each group change; when `show_group_titles` is True the group
    name is also printed as a `\\multicolumn` title row above its rows (pass
    False for a bare divider with no title, e.g. separating baseline vs.
    spatial predictors in a coefficient table).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    grouped = isinstance(df.index, pd.MultiIndex)
    n_cols = len(df.columns) + 1
    fmt = column_format or ("l" * n_cols)
    index_header = (df.index.names[-1] if grouped else df.index.name) or ""

    lines = [rf"\begin{{tabular}}{{{fmt}}}", r"\toprule"]
    header = " & ".join([_esc_tex(index_header)] + [_esc_tex(str(c)) for c in df.columns]) + r" \\"
    lines += [header, r"\midrule"]

    _unset = object()
    prev_group = _unset
    for idx, row in df.iterrows():
        group, label = idx if grouped else (None, idx)
        if grouped and group != prev_group:
            if prev_group is not _unset:
                lines.append(r"\midrule")
            if show_group_titles and group:
                lines.append(
                    rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{{_esc_tex(str(group))}}}}} \\"
                )
                lines.append(r"\midrule")
            prev_group = group
        cells = [_esc_tex(str(label))] + [_esc_tex(str(v)) for v in row.values]
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    if notes:
        lines.append(rf"\multicolumn{{{n_cols}}}{{p{{\linewidth}}}}{{\footnotesize {notes}}} \\")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines))
