import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt


def _first_existing(*paths: Path) -> Optional[Path]:
    for p in paths:
        if p.is_file():
            return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI Section 4.1 & 4.2 report figures")
    parser.add_argument("--results_dir", type=Path, default=Path("results"), help="Directory containing experiment JSONs")
    parser.add_argument("--figures_dir", type=Path, default=Path("figures"), help="Output directory for PNG figures")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib windows after saving")
    args = parser.parse_args()

    RESULTS_DIR = args.results_dir
    PLOT_DIR = args.figures_dir
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # ---- 1. Load Classical + Selected DL Models (Clean 6-Model Option 1) ----
    models: Dict[str, Dict[str, object]] = {}

    classical_path = _first_existing(
        RESULTS_DIR / "classical_obb_test.json",
        RESULTS_DIR / "classical_results.json",
    )
    if classical_path is not None:
        with classical_path.open("r", encoding="utf-8") as f:
            c_data = json.load(f)
        for raw_key, short_label in [
            ("Hybrid Classical + Oracle Pedicel (N=1)", "Classical*\n(N=1)"),
            ("Hybrid Classical + Oracle Pedicel (N=5)", "Classical*\n(N=5)"),
        ]:
            if raw_key not in c_data:
                continue

            def _unpack_c(d: Dict[str, float]) -> Dict[str, Tuple[float, float]]:
                out: Dict[str, Tuple[float, float]] = {}
                for k in (
                    "obb_iou_3d",
                    "obb_iou_50",
                    "pedicel_err_mm",
                    "body_center_err_mm",
                    "stem_angle_deg",
                    "gripper_width_err_mm",
                    "corner_err_mm",
                ):
                    if f"{k}_mean" in d:
                        out[k] = (float(d[f"{k}_mean"]), 0.0)
                return out

            models[short_label] = {
                "overall": _unpack_c(c_data[raw_key]["overall"]),
                "by_baseline": {
                    b: _unpack_c(v) for b, v in c_data[raw_key]["by_baseline"].items()
                },
                "is_classical": True,
            }
    else:
        print(f"Skipping classical (not found in {RESULTS_DIR}): classical_obb_test.json / classical_results.json")

    dl_specs = [
        ("N=1\nTwo-Stream", RESULTS_DIR / "n1_baseline" / "n1_results.json"),
        ("N=5\nw/o Pose PE", RESULTS_DIR / "n5_no_pose_pe" / "n5_results.json"),
        ("N=5\nVar-Win 4L\n(64×64)", RESULTS_DIR / "n5_var_window_layers4" / "n5_results.json"),
        ("N=5\nVar-Win 8L\n(128×128)", RESULTS_DIR / "n5_var_window_layers8" / "n5_results.json"),
    ]

    var_window_runs: Dict[str, Dict[str, object]] = {}
    for label, path in dl_specs:
        if not path.is_file():
            print(f"Skipping (not found): {path}")
            continue
        with path.open("r", encoding="utf-8") as f:
            d = json.load(f)
        if d.get("aggregate_by_num_views"):
            var_window_runs[label.replace("\n", " ")] = d
        models[label] = {
            "overall": {k: (v["mean"], v["std"]) for k, v in d["aggregate"].items()},
            "by_baseline": {
                b: {k: (v["mean"], v["std"]) for k, v in bdict.items()}
                for b, bdict in d.get("aggregate_by_baseline", {}).items()
            },
            "is_classical": False,
        }

    print("Loaded models:", [lbl.replace("\n", " ") for lbl in models.keys()])
    if not models:
        raise SystemExit(
            f"No result JSONs found under '{RESULTS_DIR.resolve()}'. "
            "Run `python train.py` / `python evaluate.py --exp classical_obb` first, "
            "or pass `--results_dir <path>`."
        )

    # 6 distinct colors: light gray, dark gray, blue, amber, deep teal, rich purple
    PALETTE = ["#9aa0a6", "#5f6368", "#4285f4", "#fbbc04", "#00897b", "#8e24aa"]

    # =========================================================================
    # Figure 1: Overall Section 4.1 Bar Comparison (mean +/- std)
    # =========================================================================
    bar_metrics = [
        ("obb_iou_3d", "3D OBB IoU (↑)", 1.0, ".3f"),
        ("obb_iou_50", "IoU@0.50 % (↑)", 100.0, ".1f"),
        ("pedicel_err_mm", "Pedicel Error, mm (↓)", 1.0, ".2f"),
        ("body_center_err_mm", "Body Center Error, mm (↓)", 1.0, ".2f"),
        ("stem_angle_deg", "Stem-Axis Angle, deg (↓)", 1.0, ".1f"),
        ("corner_err_mm", "8-Corner Distance, mm (↓)", 1.0, ".2f"),
    ]

    labels = list(models.keys())
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.0))
    for ax, (key, title, scale, fmt) in zip(axes.flat, bar_metrics):
        means = [models[lbl]["overall"].get(key, (np.nan, 0.0))[0] * scale for lbl in labels]
        stds = [models[lbl]["overall"].get(key, (0.0, 0.0))[1] * scale for lbl in labels]
        colors = PALETTE[: len(labels)]

        bars = ax.bar(
            x, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.6, alpha=0.92
        )
        if key == "pedicel_err_mm":
            for bar, lbl in zip(bars, labels):
                if models[lbl]["is_classical"]:
                    bar.set_hatch("//")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, ha="center")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ymax = max(m + s for m, s in zip(means, stds) if np.isfinite(m))
        ax.set_ylim(0, ymax * 1.18)

        for bar, m, s, lbl in zip(bars, means, stds, labels):
            if np.isfinite(m):
                suffix = "*" if (key == "pedicel_err_mm" and models[lbl]["is_classical"]) else ""
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    m + s + ymax * 0.02,
                    f"{m:{fmt}}{suffix}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                )

    fig.suptitle(
        "Section 4.1 Overall Test Comparison (N=1,668 Windows, 3-Seed Mean ± Std)  [* = GT Pedicel Oracle]",
        fontsize=13,
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "fig1_overall_comparison.png", dpi=300, bbox_inches="tight")
    if args.show:
        plt.show()
    else:
        plt.close(fig)

    # =========================================================================
    # Figure 2: Performance vs. Inter-View Baseline (60 / 100 / 150 mm)
    # =========================================================================
    curve_metrics = [
        ("obb_iou_3d", "3D OBB IoU (↑)", 1.0),
        ("obb_iou_50", "IoU@0.50 % (↑)", 100.0),
        ("pedicel_err_mm", "Pedicel Error (mm, ↓)", 1.0),
        ("stem_angle_deg", "Stem Angle Error (°, ↓)", 1.0),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.9))
    for ax, (key, ylabel, scale) in zip(axes, curve_metrics):
        for idx, (lbl, mdata) in enumerate(models.items()):
            if key == "pedicel_err_mm" and mdata["is_classical"]:
                continue
            by_b = mdata["by_baseline"]
            if not by_b:
                continue
            b_items = sorted(by_b.items(), key=lambda kv: float(kv[0].replace("mm", "")))
            xs = [float(b.replace("mm", "")) for b, _ in b_items]
            ys = [v[key][0] * scale for _, v in b_items if key in v]
            yerr = [v[key][1] * scale for _, v in b_items if key in v]
            ls = "--" if mdata["is_classical"] else "-"
            marker = "s" if mdata["is_classical"] else "o"
            ax.errorbar(
                xs,
                ys,
                yerr=yerr,
                linestyle=ls,
                marker=marker,
                capsize=4,
                linewidth=2.0,
                color=PALETTE[idx % len(PALETTE)],
                label=lbl.replace("\n", " "),
            )
        ax.set_xticks([60, 100, 150])
        ax.set_xlabel("Inter-View Baseline (mm)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(linestyle="--", alpha=0.35)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=min(3, max(1, len(leg_labels))),
        frameon=False,
        bbox_to_anchor=(0.5, 1.13),
    )
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "fig2_baseline_curves.png", dpi=300, bbox_inches="tight")
    if args.show:
        plt.show()
    else:
        plt.close(fig)

    # =========================================================================
    # Figure 3: Zero-Shot View Scaling (N=1 -> 3 -> 5) from Variable-Window Models
    # =========================================================================
    if var_window_runs:
        vw_colors = ["#00897b", "#8e24aa"]
        vw_markers = ["o", "^"]
        fig, axes = plt.subplots(1, 4, figsize=(16.0, 3.8))
        for ax, (key, ylabel, scale) in zip(axes, curve_metrics):
            xs = []
            for idx, (lbl, d) in enumerate(var_window_runs.items()):
                by_nv = d["aggregate_by_num_views"]
                nv_items = sorted(by_nv.items(), key=lambda kv: int(kv[0].replace("N=", "")))
                xs = [int(k.replace("N=", "")) for k, _ in nv_items]
                ys = [v[key]["mean"] * scale for _, v in nv_items]
                yerr = [v[key]["std"] * scale for _, v in nv_items]
                ax.errorbar(
                    xs,
                    ys,
                    yerr=yerr,
                    marker=vw_markers[idx % len(vw_markers)],
                    capsize=4,
                    linewidth=2.2,
                    color=vw_colors[idx % len(vw_colors)],
                    label=lbl,
                )
            if xs:
                ax.set_xticks(xs)
            ax.set_xlabel("Views at Inference (N)")
            ax.set_ylabel(ylabel)
            ax.set_title(ylabel)
            ax.grid(linestyle="--", alpha=0.35)

        handles, leg_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, leg_labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
        fig.suptitle(
            "Single Variable-Window Checkpoint: Zero-Shot Scaling Across N Views (Same 1,668 Test Windows)",
            fontsize=12,
            y=1.14,
        )
        plt.tight_layout()
        fig.savefig(PLOT_DIR / "fig3_view_scaling.png", dpi=300, bbox_inches="tight")
        if args.show:
            plt.show()
        else:
            plt.close(fig)

    # =========================================================================
    # Figure 4a & 4b: Calyx-Visibility Scaling & Reference-View Occlusion Recovery
    # =========================================================================
    cal_n1_path = RESULTS_DIR / "calyx_protocol_n1.json"
    cal_n5_path = _first_existing(
        RESULTS_DIR / "calyx_protocol_n5_var_win_4l.json",
        RESULTS_DIR / "calyx_protocol_n5_4l_trainval.json",
    )
    if cal_n1_path.is_file() and cal_n5_path is not None:
        with cal_n1_path.open("r", encoding="utf-8") as f:
            p_n1 = json.load(f)
        with cal_n5_path.open("r", encoding="utf-8") as f:
            p_n5 = json.load(f)

        C_N1, C_N5 = "#4285f4", "#00897b"
        ks = list(range(6))

        # Figure 4a: Exact Calyx-Visible View Count (0 -> 5)
        fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.8))
        for ax, (key, ylabel, scale) in zip(axes, curve_metrics):
            for lbl, pdata, col, mk in [
                ("N=1 Two-Stream", p_n1, C_N1, "s"),
                ("N=5 Var-Win 4L (64×64)", p_n5, C_N5, "o"),
            ]:
                xs, ys, yerr = [], [], []
                for k in ks:
                    ek = f"exact_{k}_calyx_views"
                    if ek in pdata["exact_counts"]:
                        xs.append(k)
                        ys.append(pdata["exact_counts"][ek][key]["mean"] * scale)
                        yerr.append(pdata["exact_counts"][ek][key]["std"] * scale)
                ax.errorbar(xs, ys, yerr=yerr, marker=mk, capsize=4, lw=2.2, color=col, label=lbl)
            ax.set_xticks(ks)
            ax.set_xlabel("Calyx-Visible Views in Window")
            ax.set_ylabel(ylabel)
            ax.set_title(ylabel)
            ax.grid(linestyle="--", alpha=0.35)

        handles, leg_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, leg_labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
        fig.suptitle(
            "Performance vs. Number of Calyx-Visible Views (Test Set, 3-Seed Mean ± Std)",
            fontsize=12.5,
            y=1.14,
        )
        plt.tight_layout()
        fig.savefig(PLOT_DIR / "fig4a_calyx_view_scaling.png", dpi=300, bbox_inches="tight")
        if args.show:
            plt.show()
        else:
            plt.close(fig)

        # Figure 4b: Reference-View Occlusion Recovery (C_5 Occluded vs. Visible)
        bar_specs = [
            ("obb_iou_50", "IoU@0.50 % (↑)", 100.0, ".1f"),
            ("pedicel_err_mm", "Pedicel Error, mm (↓)", 1.0, ".2f"),
            ("stem_angle_deg", "Stem Angle, deg (↓)", 1.0, ".1f"),
        ]
        groups = [
            ("ref_calyx_occluded", "C_5 Calyx Occluded\n(N=556, 33.3%)"),
            ("ref_calyx_visible", "C_5 Calyx Visible\n(N=1,023, 61.3%)"),
        ]
        gx = np.arange(len(groups))
        w = 0.34

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
        for ax, (key, title, scale, fmt) in zip(axes, bar_specs):
            m1 = [p_n1["ref_recovery"][g][key]["mean"] * scale for g, _ in groups]
            s1 = [p_n1["ref_recovery"][g][key]["std"] * scale for g, _ in groups]
            m5 = [p_n5["ref_recovery"][g][key]["mean"] * scale for g, _ in groups]
            s5 = [p_n5["ref_recovery"][g][key]["std"] * scale for g, _ in groups]

            b1 = ax.bar(
                gx - w / 2, m1, w, yerr=s1, capsize=4, color=C_N1, edgecolor="black", lw=0.6, label="N=1 Two-Stream"
            )
            b5 = ax.bar(
                gx + w / 2, m5, w, yerr=s5, capsize=4, color=C_N5, edgecolor="black", lw=0.6, label="N=5 Var-Win 4L"
            )

            ymax = max(max(a + b for a, b in zip(m1, s1)), max(a + b for a, b in zip(m5, s5)))
            ax.set_ylim(0, ymax * 1.22)
            for bars, ms, ss in [(b1, m1, s1), (b5, m5, s5)]:
                for bar, m, s in zip(bars, ms, ss):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        m + s + ymax * 0.025,
                        f"{m:{fmt}}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="bold",
                    )
            ax.set_xticks(gx)
            ax.set_xticklabels([lbl for _, lbl in groups], fontsize=9.5)
            ax.set_title(title)
            ax.grid(axis="y", linestyle="--", alpha=0.35)

        axes[0].legend(frameon=False, loc="lower right")
        fig.suptitle("Reference-View Occlusion Recovery: N=1 vs. N=5 Var-Win 4L", fontsize=12.5, y=1.02)
        plt.tight_layout()
        fig.savefig(PLOT_DIR / "fig4b_occlusion_recovery.png", dpi=300, bbox_inches="tight")
        if args.show:
            plt.show()
        else:
            plt.close(fig)

    print(f"Saved all plots to {PLOT_DIR.resolve()}")


if __name__ == "__main__":
    main()