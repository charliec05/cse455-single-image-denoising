"""Create tables and scientific figures from completed run records."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/kodak24-v1"
FIG = ROOT / "figures"
METHODS = ("noisy", "gaussian", "bilateral", "zsn2n")
NAMES = {"noisy": "Noisy", "gaussian": "Gaussian filter", "bilateral": "Bilateral filter", "zsn2n": "ZS-N2N", "no_consistency": "Without consistency"}
COLORS = {"noisy": "#8A929A", "gaussian": "#D88B3E", "bilateral": "#785D91", "zsn2n": "#007F7B", "no_consistency": "#BB6037"}


def dump_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for values, group in sorted(groups.items()):
        entry = dict(zip(keys, values))
        entry["n"] = len(group)
        for field in ("psnr", "ssim", "seconds"):
            numbers = [row[field] for row in group]
            entry[field] = float(np.mean(numbers))
            entry[field + "_std"] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else 0.0
        result.append(entry)
    return result


def configure_plots():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#273440", "text.color": "#273440",
                         "axes.titleweight": "bold", "savefig.facecolor": "white"})


def save_figure(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=220, bbox_inches="tight")
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def build_presentation_correlation(summary):
    """A fixed-aspect scientific plot for the final slide."""
    FIG.mkdir(exist_ok=True)
    configure_plots()
    background = "#FAFBFD"
    fig = plt.figure(figsize=(6.32, 3.37), facecolor=background)
    ax = fig.add_axes([.12, .29, .85, .68], facecolor=background)
    for method, color, marker in (("zsn2n", "#008699", "o"),
                                  ("gaussian", "#8A98A9", "s")):
        rows = sorted((r for r in summary["correlation"] if r["method"] == method),
                      key=lambda r: r["rho"])
        ax.plot([r["rho"] for r in rows], [r["psnr"] for r in rows],
                marker=marker, color=color, label=NAMES[method],
                linewidth=2, markersize=6)
    ax.set(xlim=(-.025, 1.025), ylim=(20, 30), xticks=[0, .25, .5, .75, 1],
           yticks=[20, 22, 24, 26, 28, 30])
    ax.set_xlabel("Correlated variance fraction ρ", fontsize=12, labelpad=7)
    ax.set_ylabel("PSNR (dB)", fontsize=12)
    ax.tick_params(labelsize=11, length=0, colors="#53657B")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E7EC")
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#D1D9E2")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.26), ncol=2,
              frameon=False, fontsize=11, handlelength=1.4, columnspacing=1)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"presentation_correlation.{ext}", dpi=250,
                    facecolor=background)
    plt.close(fig)


def build_plots(summary, cases):
    FIG.mkdir(exist_ok=True)
    configure_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    for ax, noise in zip(axes, ("gaussian", "poisson")):
        for method in METHODS:
            rows = sorted((r for r in summary["main"] if r["noise"] == noise and r["method"] == method), key=lambda r: r["level"])
            ax.plot([r["level"] for r in rows], [r["psnr"] for r in rows], "o-", color=COLORS[method], label=NAMES[method], linewidth=1.8, markersize=4)
        ax.set(title="Gaussian noise" if noise == "gaussian" else "Poisson noise", ylabel="Mean PSNR (dB)", xlabel="σ (0–255 scale)" if noise == "gaussian" else "λ (larger means less noise)", xticks=[10, 25, 50])
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=9, frameon=False)
    save_figure(fig, "quality_by_condition")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    for ax, noise in zip(axes, ("gaussian", "poisson")):
        for method in ("zsn2n", "no_consistency"):
            rows = sorted((r for r in summary["trajectory"] if r["noise"] == noise and r["method"] == method), key=lambda r: r["step"])
            ax.plot([r["step"] for r in rows], [r["psnr"] for r in rows], "o-", color=COLORS[method], label=NAMES[method], linewidth=1.8, markersize=4)
        ax.set(title=f"{noise.title()} {'σ' if noise == 'gaussian' else 'λ'} = 25", xlabel="Optimization step", ylabel="Mean PSNR (dB)", xticks=[100, 250, 500, 1000])
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=9)
    save_figure(fig, "iteration_ablation")

    fig, ax = plt.subplots(figsize=(6.8, 3.6), constrained_layout=True)
    for method in METHODS:
        rows = sorted((r for r in summary["correlation"] if r["method"] == method), key=lambda r: r["rho"])
        ax.plot([r["rho"] for r in rows], [r["psnr"] for r in rows], "o-", color=COLORS[method], label=NAMES[method], linewidth=1.8, markersize=4)
    ax.set(xlabel="Correlated variance fraction ρ", ylabel="Mean PSNR (dB)", xticks=[0, .25, .5, 1], title="Fixed marginal noise level: σ = 25")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=9, ncol=2)
    save_figure(fig, "correlated_noise")
    build_presentation_correlation(summary)

    selection = []
    for case in cases:
        if case["stage"] == "main" and case["noise"] == "gaussian" and case["level"] == 25:
            scores = {s["method"]: s for s in case["scores"]}
            selection.append((scores["zsn2n"]["psnr"] - scores["gaussian"]["psnr"], case))
    selection.sort(key=lambda pair: (pair[0], pair[1]["image_id"]))
    example_metadata = {}
    for label, selected in (("median", selection[(len(selection)-1)//2]), ("worst", selection[0])):
        difference, case = selected
        array = np.load(ROOT / case["arrays_path"])
        scores = {s["method"]: s for s in case["scores"]}
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), constrained_layout=True)
        for ax, method in zip(axes, ("clean", *METHODS)):
            ax.imshow(np.clip(array[method], 0, 1), interpolation="nearest")
            title = "Clean" if method == "clean" else {"noisy": "Noisy", "gaussian": "Gaussian", "bilateral": "Bilateral", "zsn2n": "ZS-N2N"}[method]
            ax.set_title(title, fontsize=20, pad=10)
            ax.axis("off")
        save_figure(fig, f"example_{label}")
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), constrained_layout=True)
        for ax, method in zip(axes, ("clean", *METHODS)):
            ax.imshow(np.clip(array[method][80:176, 80:176], 0, 1), interpolation="nearest")
            ax.set_title("Clean" if method == "clean" else {"noisy": "Noisy", "gaussian": "Gaussian", "bilateral": "Bilateral", "zsn2n": "ZS-N2N"}[method], fontsize=20)
            ax.axis("off")
        save_figure(fig, f"detail_{label}")
        example_metadata[label] = {"case_id": case["case_id"], "image_id": case["image_id"], "noise": "gaussian", "level": 25,
                                   "selection": "lower median" if label == "median" else "minimum", "ranked_by": "ZS-N2N minus Gaussian filter PSNR across all 24 Gaussian sigma25 test cases",
                                   "delta_psnr": difference, "detail_crop": {"top": 80, "left": 80, "height": 96, "width": 96}, "scores": scores}
    (FIG / "examples.json").write_text(json.dumps(example_metadata, indent=2) + "\n")
    chosen = selection[(len(selection)-1)//2][1]
    noisy = np.load(ROOT / chosen["arrays_path"])["noisy"]
    first = .5 * (noisy[0::2, 1::2] + noisy[1::2, 0::2])
    second = .5 * (noisy[0::2, 0::2] + noisy[1::2, 1::2])
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), constrained_layout=True)
    for ax, arr, title in zip(axes, (noisy, first, second), ("Noisy · 256×256", "View A · 128×128", "View B · 128×128")):
        ax.imshow(np.clip(arr, 0, 1), interpolation="nearest")
        ax.set_title(title, fontsize=20)
        ax.axis("off")
    save_figure(fig, "paired_views")


def summarize(partial=False):
    cases = [json.loads(path.read_text()) for path in sorted((RUN / "cases").glob("*.json"))]
    bad = [c["case_id"] for c in cases if c["status"] != "completed"]
    if bad:
        raise RuntimeError(f"Failed cases remain: {bad}")
    counts = dict(Counter(case["stage"] for case in cases))
    if not partial:
        expected_counts = {"main": 144, "ablation": 16, "correlated": 24}
        if counts != expected_counts:
            raise RuntimeError(f"Incomplete experiment: {counts}")
        audit = json.loads((RUN / "audit.json").read_text())
        case_ids = {case["case_id"] for case in cases}
        if (audit.get("status") != "pass" or audit.get("validated_total") != 184
                or audit.get("validated_counts") != expected_counts
                or len(case_ids) != 184
                or set(audit.get("validated_case_ids", [])) != case_ids):
            raise RuntimeError("Final summary and figures require a passing audit of all 184 current cases")
    all_rows, curves = [], []
    for case in cases:
        common = {key: case[key] for key in ("case_id", "stage", "image_id", "noise", "level", "rho", "seed_label", "noise_seed", "init_seed")}
        all_rows.extend({**common, **{k: v for k, v in score.items() if k != "parameters"}} for score in case["scores"])
        curves.extend({**common, **cp} for cp in case["checkpoints"])
    main = aggregate([r for r in all_rows if r["stage"] == "main"], ("noise", "level", "method"))
    subset = set(json.loads((ROOT / "configs/experiment.json").read_text())["ablation_ids"])
    paired_main = [r for r in all_rows if r["stage"] == "main" and r["image_id"] in subset and r["level"] == 25]
    ablations = [r for r in all_rows if r["stage"] == "ablation"]
    ablation_summary = []
    for noise in ("gaussian", "poisson"):
        full = {r["image_id"]: r for r in paired_main if r["noise"] == noise and r["method"] == "zsn2n"}
        removed = {r["image_id"]: r for r in ablations if r["noise"] == noise}
        ids = sorted(full.keys() & removed.keys())
        if ids:
            ablation_summary.append({"noise": noise, "level": 25, "n": len(ids),
                                     "full_psnr": float(np.mean([full[i]["psnr"] for i in ids])),
                                     "no_consistency_psnr": float(np.mean([removed[i]["psnr"] for i in ids])),
                                     "delta_psnr": float(np.mean([full[i]["psnr"]-removed[i]["psnr"] for i in ids])),
                                     "full_ssim": float(np.mean([full[i]["ssim"] for i in ids])),
                                     "no_consistency_ssim": float(np.mean([removed[i]["ssim"] for i in ids])),
                                     "full_seconds": float(np.mean([full[i]["seconds"] for i in ids])),
                                     "no_consistency_seconds": float(np.mean([removed[i]["seconds"] for i in ids]))})
    correlation_rows = [r for r in all_rows if r["stage"] == "correlated"]
    correlation_rows += [r for r in paired_main if r["noise"] == "gaussian"]
    trajectory_rows = [r for r in curves if r["image_id"] in subset and r["level"] == 25 and r["stage"] in ("main", "ablation")]
    summary = {"run_id": "kodak24-v1", "complete": not partial, "counts": counts, "main": main,
               "ablation": ablation_summary, "correlation": aggregate(correlation_rows, ("rho", "method")),
               "trajectory": aggregate(trajectory_rows, ("noise", "level", "method", "step"))}
    correlation_cases = [c for c in cases if c["stage"] == "correlated" or (c["stage"] == "main" and c["noise"] == "gaussian" and c["level"] == 25 and c["image_id"] in subset)]
    noise_correlations = defaultdict(list)
    for case in correlation_cases:
        arrays = np.load(ROOT / case["arrays_path"])
        noise = arrays["noisy"].astype(np.float64) - arrays["clean"].astype(np.float64)
        first = .5 * (noise[0::2, 1::2] + noise[1::2, 0::2])
        second = .5 * (noise[0::2, 0::2] + noise[1::2, 1::2])
        noise_correlations[case["rho"]].append(float(np.corrcoef(first.ravel(), second.ravel())[0, 1]))
    summary["paired_noise_correlation"] = [{"rho": rho, "n": len(values), "observed_mean": float(np.mean(values)), "theoretical": 12*rho/(9+4*rho)} for rho, values in sorted(noise_correlations.items())]
    summary["paired_comparisons"] = []
    for noise, level in json.loads((ROOT / "configs/experiment.json").read_text())["conditions"]:
        rows = [r for r in all_rows if r["stage"] == "main" and r["noise"] == noise and r["level"] == level]
        for baseline in ("gaussian", "bilateral", "noisy"):
            left = {r["image_id"]: r for r in rows if r["method"] == "zsn2n"}
            right = {r["image_id"]: r for r in rows if r["method"] == baseline}
            if left:
                differences = [left[i]["psnr"] - right[i]["psnr"] for i in sorted(left)]
                summary["paired_comparisons"].append({"noise": noise, "level": level, "baseline": baseline, "n": len(differences),
                                                      "delta_psnr": float(np.mean(differences)), "delta_std": float(np.std(differences, ddof=1)) if len(differences)>1 else 0,
                                                      "wins": int(np.sum(np.array(differences)>0)), "min_delta": min(differences), "max_delta": max(differences)})
    destination = RUN / ("partial_summary.json" if partial else "summary.json")
    destination.write_text(json.dumps(summary, indent=2) + "\n")
    if not partial:
        dump_csv(RUN / "per_image.csv", all_rows)
        dump_csv(RUN / "checkpoints.csv", curves)
        dump_csv(RUN / "main_summary.csv", main)
        dump_csv(RUN / "ablation_summary.csv", ablation_summary)
        dump_csv(RUN / "correlation_summary.csv", summary["correlation"])
        build_plots(summary, cases)
    print(json.dumps({"counts": counts, "complete": not partial, "summary": str(destination)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    summarize(parser.parse_args().partial)
