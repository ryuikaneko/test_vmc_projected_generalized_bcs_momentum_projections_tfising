#!/usr/bin/env python3
"""
Analyze 2D transverse-field Ising VMC data and plot energy / V-score size dependence.

Expected run layout (inside a repository/archive):

    test_01/work/ohtaka_L4_.../
        stage1_none/
            summary.txt or history.csv
        stage2_full/
            summary.txt or history.csv

Interpretation:
    stage1_none -> No projection
    stage2_full -> Full projection

For each stage:
  * Prefer summary.txt when present.
  * Otherwise use the last row of history.csv.

The code stores only variance_per_site, so V-score is reconstructed as

    Vscore = N * Var(H) / E^2
           = variance_per_site / (E/N)^2,

with N = L^2.

Outputs:
    selected_tfising.csv
    energy_fit_results.csv
    energy_vs_L_2d.png
    finite_size_fit_2d.png       # E/L^2 vs 1/L^3
    vscore_vs_L_2d.png
    vscore_vs_invL3_2d.png

An optional reference table can be supplied with --reference-2d.  The parser
accepts the Markdown table format used in the accompanying _exact_ene_2d file.
"""

from __future__ import annotations

import argparse
import math
import re
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


STAGE_LABELS = {
    "stage1_none": "No projection",
    "stage2_full": "Full projection",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot 2D TFIM VMC energy and V-score finite-size dependence."
    )
    p.add_argument(
        "repo",
        help="Repository directory or .tgz/.tar.gz/.tar archive",
    )
    p.add_argument(
        "--reference-2d",
        default=None,
        help="Optional reference energy table (Markdown/plain-text table)",
    )
    p.add_argument(
        "--outdir",
        default="tfising_size_scaling",
        help="Output directory (default: tfising_size_scaling)",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="PNG resolution (default: 180)",
    )
    p.add_argument(
        "--no-energy-fit",
        action="store_true",
        help="Do not draw linear E/L^2 vs 1/L^3 fits",
    )
    p.add_argument(
        "--linear-vscore-y",
        action="store_true",
        help="Use a linear V-score y axis instead of the default logarithmic scale",
    )
    return p.parse_args()


def parse_key_value_summary(path: Path) -> dict[str, float | str]:
    out: dict[str, float | str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            key, raw = parts
            try:
                out[key] = float(raw)
            except ValueError:
                out[key] = raw
    return out


def parse_history_last(path: Path) -> dict[str, float | int]:
    df = pd.read_csv(path)
    if df.empty:
        raise RuntimeError(f"Empty history file: {path}")
    row = df.iloc[-1]
    out: dict[str, float | int] = {}
    for key in ["E", "Eerr", "variance_per_site", "acceptance", "step_norm"]:
        if key in row.index and pd.notna(row[key]):
            out[key] = float(row[key])
    if "iter" in row.index and pd.notna(row["iter"]):
        out["iter_last"] = int(row["iter"])
    return out


def locate_repo_root(path: Path) -> Path:
    """Locate a directory containing test_01/work."""
    if (path / "test_01" / "work").is_dir():
        return path

    candidates = []
    for p in path.rglob("test_01"):
        if p.is_dir() and (p / "work").is_dir():
            candidates.append(p.parent)

    # Remove duplicates while preserving order.
    uniq = []
    seen = set()
    for c in candidates:
        rc = c.resolve()
        if rc not in seen:
            uniq.append(c)
            seen.add(rc)

    if len(uniq) == 1:
        return uniq[0]
    if len(uniq) == 0:
        raise RuntimeError(f"Could not find test_01/work under {path}")
    raise RuntimeError(
        "Multiple candidate repository roots found: " + ", ".join(map(str, uniq))
    )


def prepare_repo(input_path: Path):
    """Return (repo_root, TemporaryDirectory-or-None)."""
    if input_path.is_dir():
        return locate_repo_root(input_path), None

    lower = input_path.name.lower()
    if lower.endswith(".tgz") or lower.endswith(".tar.gz") or lower.endswith(".tar"):
        tmp = tempfile.TemporaryDirectory(prefix="tfising_vmc_")
        tmp_path = Path(tmp.name)
        mode = "r:gz" if (lower.endswith(".tgz") or lower.endswith(".tar.gz")) else "r"
        with tarfile.open(input_path, mode) as tf:
            # Prefer the safe data-only extraction filter when available.
            try:
                tf.extractall(tmp_path, filter="data")
            except TypeError:
                tf.extractall(tmp_path)
        return locate_repo_root(tmp_path), tmp

    raise RuntimeError("repo must be a directory or .tgz/.tar.gz/.tar archive")


def collect_data(repo_root: Path) -> pd.DataFrame:
    work = repo_root / "test_01" / "work"
    rows = []

    run_dirs = sorted(p for p in work.iterdir() if p.is_dir())
    for run_dir in run_dirs:
        m = re.search(r"(?:^|_)L(\d+)(?:_|$)", run_dir.name)
        if not m:
            continue
        L = int(m.group(1))
        N = L * L

        # Optional metadata from the run-directory name.
        gm = re.search(r"_G([0-9.]+)(?:_|$)", run_dir.name)
        Gamma_from_name = float(gm.group(1)) if gm else np.nan

        for stage_dir_name, label in STAGE_LABELS.items():
            stage_dir = run_dir / stage_dir_name
            if not stage_dir.is_dir():
                continue

            summary = stage_dir / "summary.txt"
            history = stage_dir / "history.csv"

            row = {
                "L": L,
                "N": N,
                "stage": stage_dir_name,
                "ansatz": label,
                "run_dir": str(run_dir),
                "data_dir": str(stage_dir),
                "Gamma": Gamma_from_name,
            }

            if summary.exists():
                vals = parse_key_value_summary(summary)
                if "E" not in vals or "variance_per_site" not in vals:
                    continue
                row["source"] = "summary"
                row["E"] = float(vals["E"])
                row["Eerr"] = float(vals.get("Eerr", np.nan))
                row["variance_per_site"] = float(vals["variance_per_site"])
                if isinstance(vals.get("Gamma"), (float, int)):
                    row["Gamma"] = float(vals["Gamma"])
                row["iter_last"] = np.nan
            elif history.exists():
                vals = parse_history_last(history)
                if "E" not in vals or "variance_per_site" not in vals:
                    continue
                row["source"] = "history_last"
                row["E"] = float(vals["E"])
                row["Eerr"] = float(vals.get("Eerr", np.nan))
                row["variance_per_site"] = float(vals["variance_per_site"])
                row["iter_last"] = vals.get("iter_last", np.nan)
            else:
                continue

            row["energy_per_site"] = row["E"] / N
            row["energy_err_per_site"] = row["Eerr"] / N

            # V-score definition used in the earlier Heisenberg analysis:
            #   V = N Var(H) / E^2
            # variance_per_site = Var(H)/N
            # therefore V = variance_per_site / (E/N)^2.
            eps = row["energy_per_site"]
            row["vscore_est"] = row["variance_per_site"] / (eps * eps)
            row["x_invL3"] = 1.0 / (L ** 3)

            rows.append(row)

    if not rows:
        raise RuntimeError(f"No stage1_none/stage2_full data found under {work}")

    df = pd.DataFrame(rows)
    return df.sort_values(["ansatz", "L"]).reset_index(drop=True)


def _clean_numeric_text(s: str) -> str:
    # Normalize minus signs and strip Markdown adornments/approximation symbols.
    s = s.replace("−", "-").replace("–", "-")
    s = s.replace("**", "").replace("≈", "")
    return s.strip()


def _first_float(s: str) -> float | None:
    s = _clean_numeric_text(s)
    # Strip uncertainty notation such as -0.66944454(3).
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def parse_reference_table(path: Path) -> tuple[pd.DataFrame, float | None]:
    """
    Parse the user's Markdown-style reference table.

    Expected useful columns are roughly:
        L | E0 | E0/L^2 | type
    and an optional infinity row.
    """
    finite = []
    e_inf = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < 3:
                continue

            Lcell = _clean_numeric_text(cells[0])
            if "---" in Lcell or Lcell.lower() == "l" or "\\(L\\)" in Lcell:
                continue

            if "infty" in Lcell or "∞" in Lcell:
                e_inf = _first_float(cells[2])
                continue

            Lval = _first_float(Lcell)
            e0 = _first_float(cells[1])
            eps = _first_float(cells[2])
            kind = _clean_numeric_text(cells[3]) if len(cells) >= 4 else "reference"
            if Lval is None or eps is None:
                continue

            L = int(round(Lval))
            finite.append(
                {
                    "L": L,
                    "N": L * L,
                    "E0": e0,
                    "energy_per_site": eps,
                    "kind": kind,
                    "x_invL3": 1.0 / (L ** 3),
                }
            )

    return pd.DataFrame(finite), e_inf


def linear_fit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if len(x) < 2:
        return {
            "intercept": np.nan,
            "slope": np.nan,
            "intercept_stderr": np.nan,
            "r2": np.nan,
        }

    coeff, cov = np.polyfit(x, y, 1, cov=True) if len(x) >= 3 else (np.polyfit(x, y, 1), None)
    slope = float(coeff[0])
    intercept = float(coeff[1])
    yhat = slope * x + intercept
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    if cov is None:
        intercept_stderr = np.nan
    else:
        intercept_stderr = float(math.sqrt(max(cov[1, 1], 0.0)))

    return {
        "intercept": intercept,
        "slope": slope,
        "intercept_stderr": intercept_stderr,
        "r2": r2,
    }


def add_history_markers(ax, g: pd.DataFrame, xcol: str, ycol: str):
    hist = g[g["source"] == "history_last"]
    for _, r in hist.iterrows():
        ax.annotate(
            "*",
            (r[xcol], r[ycol]),
            xytext=(5, 5),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=12,
        )


def plot_energy_vs_L(df, ref_df, outpath: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(8.4, 5.5))

    if ref_df is not None and not ref_df.empty:
        r = ref_df.sort_values("L")
        ax.plot(
            r["L"],
            r["energy_per_site"],
            marker="D",
            markerfacecolor="white",
            markeredgecolor="black",
            color="black",
            linewidth=1.5,
            label="Reference (ED/PTMRG/scaling)",
            zorder=2,
        )

    for ansatz in ["No projection", "Full projection"]:
        g = df[df["ansatz"] == ansatz].sort_values("L")
        if g.empty:
            continue
        ax.errorbar(
            g["L"],
            g["energy_per_site"],
            yerr=g["energy_err_per_site"],
            marker="o",
            capsize=3,
            label=ansatz,
            zorder=3,
        )
        add_history_markers(ax, g, "L", "energy_per_site")

    ax.set_xlabel("Linear size L")
    ax.set_ylabel(r"Energy per site $E/L^2$")
    ax.set_title("2D transverse-field Ising: energy vs size")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.subplots_adjust(right=0.69, bottom=0.18)
    fig.text(
        0.125,
        0.02,
        "* history.csv last row is used because summary.txt is absent",
        ha="left",
        va="bottom",
        fontsize=9,
    )
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_energy_fit(df, ref_df, ref_e_inf, fit_rows, outpath: Path, dpi: int, draw_fit: bool):
    fig, ax = plt.subplots(figsize=(8.7, 5.5))

    if ref_df is not None and not ref_df.empty:
        r = ref_df.sort_values("x_invL3")
        ax.plot(
            r["x_invL3"],
            r["energy_per_site"],
            marker="D",
            markerfacecolor="white",
            markeredgecolor="black",
            color="black",
            linewidth=1.5,
            label="Reference (ED/PTMRG/scaling)",
            zorder=2,
        )
    if ref_e_inf is not None:
        ax.scatter(
            [0.0],
            [ref_e_inf],
            marker="*",
            s=130,
            color="black",
            label=f"Reference thermodynamic limit ({ref_e_inf:.7f})",
            zorder=4,
        )

    for ansatz in ["No projection", "Full projection"]:
        g = df[df["ansatz"] == ansatz].sort_values("x_invL3")
        if g.empty:
            continue
        fit = next((r for r in fit_rows if r["ansatz"] == ansatz), None)
        lab = ansatz
        if fit is not None and np.isfinite(fit["e_inf"]):
            lab += f" (e_inf={fit['e_inf']:.8f})"

        eb = ax.errorbar(
            g["x_invL3"],
            g["energy_per_site"],
            yerr=g["energy_err_per_site"],
            marker="o",
            capsize=3,
            label=lab,
            zorder=3,
        )
        series_color = eb.lines[0].get_color()
        add_history_markers(ax, g, "x_invL3", "energy_per_site")

        if draw_fit and fit is not None and np.isfinite(fit["e_inf"]):
            xmax = float(g["x_invL3"].max()) * 1.03
            xx = np.linspace(0.0, xmax, 200)
            yy = fit["e_inf"] + fit["slope"] * xx
            ax.plot(xx, yy, linewidth=1.5, color=series_color, zorder=1)

    ax.set_xlabel(r"$1/L^3$")
    ax.set_ylabel(r"Energy per site $E/L^2$")
    ax.set_title("2D transverse-field Ising: finite-size scaling")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.subplots_adjust(right=0.66, bottom=0.18)
    fig.text(
        0.125,
        0.02,
        "* history.csv last row is used because summary.txt is absent",
        ha="left",
        va="bottom",
        fontsize=9,
    )
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_vscore(df, xcol: str, xlabel: str, title: str, outpath: Path, dpi: int, log_y: bool):
    fig, ax = plt.subplots(figsize=(8.2, 5.4))

    for ansatz in ["No projection", "Full projection"]:
        g = df[df["ansatz"] == ansatz].sort_values(xcol)
        if g.empty:
            continue
        ax.plot(g[xcol], g["vscore_est"], marker="o", label=ansatz)
        add_history_markers(ax, g, xcol, "vscore_est")

    if log_y:
        ax.set_yscale("log")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Estimated V-score")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.subplots_adjust(right=0.72, bottom=0.18)
    fig.text(
        0.125,
        0.02,
        r"$V=N\,\mathrm{Var}(H)/E^2=\mathrm{variance\_per\_site}/(E/N)^2$; "
        "* history last row used",
        ha="left",
        va="bottom",
        fontsize=9,
    )
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()

    repo_input = Path(args.repo).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    repo_root, tmp = prepare_repo(repo_input)
    try:
        df = collect_data(repo_root)
        df.to_csv(outdir / "selected_tfising.csv", index=False)

        ref_df = None
        ref_e_inf = None
        if args.reference_2d:
            ref_path = Path(args.reference_2d).expanduser().resolve()
            ref_df, ref_e_inf = parse_reference_table(ref_path)
            if not ref_df.empty:
                ref_df.to_csv(outdir / "reference_2d_parsed.csv", index=False)

        fit_rows = []
        for ansatz in ["No projection", "Full projection"]:
            g = df[df["ansatz"] == ansatz].sort_values("x_invL3")
            if g.empty:
                continue
            fit = linear_fit(
                g["x_invL3"].to_numpy(dtype=float),
                g["energy_per_site"].to_numpy(dtype=float),
            )
            fit_rows.append(
                {
                    "ansatz": ansatz,
                    "n_points": len(g),
                    "L_values": ",".join(map(str, sorted(g["L"].astype(int).tolist()))),
                    "e_inf": fit["intercept"],
                    "slope": fit["slope"],
                    "e_inf_stderr": fit["intercept_stderr"],
                    "r2": fit["r2"],
                }
            )
        pd.DataFrame(fit_rows).to_csv(outdir / "energy_fit_results.csv", index=False)

        plot_energy_vs_L(
            df,
            ref_df,
            outdir / "energy_vs_L_2d.png",
            args.dpi,
        )
        plot_energy_fit(
            df,
            ref_df,
            ref_e_inf,
            fit_rows,
            outdir / "finite_size_fit_2d.png",
            args.dpi,
            draw_fit=not args.no_energy_fit,
        )
        plot_vscore(
            df,
            "L",
            "Linear size L",
            "2D transverse-field Ising: estimated V-score vs size",
            outdir / "vscore_vs_L_2d.png",
            args.dpi,
            log_y=not args.linear_vscore_y,
        )
        plot_vscore(
            df,
            "x_invL3",
            r"$1/L^3$",
            "2D transverse-field Ising: estimated V-score vs finite-size variable",
            outdir / "vscore_vs_invL3_2d.png",
            args.dpi,
            log_y=not args.linear_vscore_y,
        )

        print(f"Repository root: {repo_root}")
        print(f"Output directory: {outdir}")
        print()
        print(df[[
            "L", "ansatz", "source", "E", "energy_per_site",
            "variance_per_site", "vscore_est", "iter_last"
        ]].to_string(index=False))
        print()
        print("Generated:")
        for name in [
            "selected_tfising.csv",
            "energy_fit_results.csv",
            "energy_vs_L_2d.png",
            "finite_size_fit_2d.png",
            "vscore_vs_L_2d.png",
            "vscore_vs_invL3_2d.png",
        ]:
            print(f"  {outdir / name}")

    finally:
        if tmp is not None:
            tmp.cleanup()


if __name__ == "__main__":
    main()
