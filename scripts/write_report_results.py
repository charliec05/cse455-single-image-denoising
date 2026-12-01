"""Fill report tables and numeric prose from audited experiment results."""

import json
from collections import Counter
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/kodak24-v1"


def write_results():
    summary = json.loads((RUN / "summary.json").read_text())
    audit = json.loads((RUN / "audit.json").read_text())
    expected_counts = {"main": 144, "ablation": 16, "correlated": 24}
    if (not summary["complete"] or summary.get("counts") != expected_counts
            or audit.get("status") != "pass" or audit.get("validated_total") != 184
            or audit.get("validated_counts") != expected_counts):
        raise RuntimeError("Report results require a complete summary and passing independent audit")
    cases = [json.loads(p.read_text()) for p in sorted((RUN / "cases").glob("*.json"))]
    case_ids = {case["case_id"] for case in cases}
    if (dict(Counter(case["stage"] for case in cases)) != expected_counts
            or len(case_ids) != 184 or any(case["status"] != "completed" for case in cases)
            or set(audit.get("validated_case_ids", [])) != case_ids):
        raise RuntimeError("Current case records do not match the 184 audited cases")
    examples = json.loads((ROOT / "figures/examples.json").read_text())
    conditions = json.loads((ROOT / "configs/experiment.json").read_text())["conditions"]

    def row(noise, level, method):
        return next(r for r in summary["main"] if (r["noise"], r["level"], r["method"]) == (noise, level, method))

    def correlation(rho, method):
        return next(r for r in summary["correlation"] if r["rho"] == rho and r["method"] == method)

    def ablation(noise):
        return next(r for r in summary["ablation"] if r["noise"] == noise)

    def trajectory(noise, step, method="zsn2n"):
        return next(r for r in summary["trajectory"] if (r["noise"], r["step"], r["method"]) == (noise, step, method))

    g, p = row("gaussian", 25, "zsn2n"), row("poisson", 25, "zsn2n")
    stronger = lambda noise, level: max(row(noise, level, m)["psnr"] for m in ("gaussian", "bilateral"))
    wins = sum(row(noise, level, "zsn2n")["psnr"] > stronger(noise, level) for noise, level in conditions)
    gains = [row(noise, level, "zsn2n")["psnr"] - stronger(noise, level) for noise, level in conditions]
    ag, ap = ablation("gaussian"), ablation("poisson")
    corr_start, corr_end = correlation(0, "zsn2n"), correlation(1, "zsn2n")
    corr_change = corr_end["psnr"] - corr_start["psnr"]
    median, worst = examples["median"], examples["worst"]
    if median["image_id"] != "kodim06" or worst["image_id"] != "kodim14":
        raise RuntimeError("Selected examples changed; inspect the panels before reusing the boat/rafting observations")
    net_times = [score["seconds"] for case in cases if case["stage"] == "main" for score in case["scores"] if score["method"] == "zsn2n"]

    condition_phrase = "all six" if wins == 6 else f"{wins} of the six"
    abstract = f"""We reproduce Zero-Shot Noise2Noise, a small convolutional denoiser fitted separately to one noisy image without clean training targets. Our implementation uses 22,275 parameters and 1,000 optimization steps per image. We evaluate all 24 Kodak center crops under three Gaussian and three Poisson noise settings, using separate Berkeley images to select classical filter parameters. The network achieves higher mean PSNR than both filters in {condition_phrase} conditions. At Gaussian $\\sigma=25$, it reaches {g['psnr']:.2f}~dB and {g['ssim']:.3f} SSIM, taking {g['seconds']:.1f} seconds per image on an M4 Max. Matched eight-image ablations change PSNR by {ag['delta_psnr']:+.2f}~dB for Gaussian noise and {ap['delta_psnr']:+.2f}~dB for Poisson noise when consistency is included. A fixed-variance correlated-noise test changes the network's PSNR by {corr_change:+.2f}~dB at the strongest correlation setting. The results show the method's quality--time tradeoff and the importance of its noise assumptions. The evaluation uses one realization per image and condition and does not compare against other neural denoisers.
"""
    (ROOT / "report/abstract_text.tex").write_text(abstract)

    quality_rows = []
    for noise, level in conditions:
        label = ("Gaussian $\\sigma=" if noise == "gaussian" else "Poisson $\\lambda=") + str(level) + "$"
        cells = [f"{row(noise, level, method)['psnr']:.2f} / {row(noise, level, method)['ssim']:.3f}" for method in ("noisy", "gaussian", "bilateral", "zsn2n")]
        quality_rows.append(label + " & " + " & ".join(cells) + r"\\")
    quality_table = "\n".join(quality_rows)
    runtime_rows = []
    for method, name, device in (("gaussian", "Gaussian filter", "CPU"), ("bilateral", "Bilateral filter", "CPU"), ("zsn2n", "ZS-N2N", "MPS")):
        values = [score["seconds"] for case in cases if case["stage"] == "main" for score in case["scores"] if score["method"] == method]
        runtime_rows.append(f"{name} & {device} & {statistics.mean(values):.3f} & {statistics.median(values):.3f} & {statistics.stdev(values):.3f}" + r"\\")
    runtime_table = "\n".join(runtime_rows)
    ablation_table = "\n".join(f"{name} & {a['full_psnr']:.2f} & {a['no_consistency_psnr']:.2f} & {a['delta_psnr']:+.2f} & {a['full_seconds']:.2f} & {a['no_consistency_seconds']:.2f}" + r"\\" for name, a in (("Gaussian 25", ag), ("Poisson 25", ap)))
    correlation_table = "\n".join(f"{r['rho']:g} & {r['theoretical']:.3f} & {r['observed_mean']:.3f}" + r"\\" for r in summary["paired_noise_correlation"])
    if ag["delta_psnr"] > 0 and ap["delta_psnr"] > 0:
        consistency_direction = "improves mean PSNR in both tested noise models"
    elif ag["delta_psnr"] < 0 and ap["delta_psnr"] < 0:
        consistency_direction = "reduces mean PSNR in both tested noise models"
    else:
        consistency_direction = "has different effects across the tested noise models"
    faster = [a["no_consistency_seconds"] < a["full_seconds"] for a in (ag, ap)]
    if all(faster):
        runtime_interpretation = "The no-consistency variant is faster in both measured conditions. Its lower runtime should therefore be considered together with the change in quality."
    elif any(faster):
        runtime_interpretation = "The observed runtime effect differs across the two noise conditions, so quality and processing time should be compared together."
    else:
        runtime_interpretation = "Removing this branch does not reduce mean runtime in either measured condition; the timing table reports the observed outcome."
    g_gain = trajectory("gaussian", 1000)["psnr"] - trajectory("gaussian", 500)["psnr"]
    p_gain = trajectory("poisson", 1000)["psnr"] - trajectory("poisson", 500)["psnr"]
    text = r"""\section{Results}
\label{sec:results}

The complete run contains 144 main fits, 16 no-consistency fits, and 24 additional correlated-noise fits. All 184 cases passed an independent audit of their saved arrays, source hashes, regenerated noise, and recomputed PSNR/SSIM. There are no failed or omitted cases in the reported matrix. Each main-condition mean uses 24 images; ablations and correlation comparisons use the same eight preselected images.

\subsection{Quality across noise conditions}

\begin{table}[H]
\centering\small
\setlength{\tabcolsep}{4pt}
\caption{Mean PSNR (dB) / SSIM on the 24 Kodak center crops. Inputs and predictions are scored without clipping. Filter settings were chosen separately for each condition on development images.}
\label{tab:quality}
\begin{tabular}{lrrrr}
\toprule
Condition & Noisy & Gaussian filter & Bilateral filter & ZS-N2N\\
\midrule
QUALITY_ROWS
\bottomrule
\end{tabular}
\end{table}

""" + f"""Table~\\ref{{tab:quality}} gives all six conditions. \\method{{}} has higher mean PSNR than both filters in {wins}/6 conditions. Its difference from the stronger filter mean ranges from {min(gains):+.2f} to {max(gains):+.2f}~dB. At Gaussian $\\sigma=25$, the network reaches {g['psnr']:.2f}~dB and {g['ssim']:.3f} SSIM; at Poisson $\\lambda=25$, it reaches {p['psnr']:.2f}~dB and {p['ssim']:.3f} SSIM. These comparisons concern the two implemented filters. They do not rank \\method{{}} against modern pretrained or self-supervised neural denoisers.

""" + r"""\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{quality_by_condition.pdf}
\caption{Quality across the six noise settings. Increasing Gaussian $\sigma$ adds noise, whereas increasing Poisson $\lambda$ reduces it. Lines connect condition means, not additional observations.}
\label{fig:quality}
\end{figure}

The aggregate table can hide differences between scenes. The released per-image CSV records every score; the summary standard deviations describe variation across images, not repeated noise draws. We therefore use matched visual examples as a second check on what the numerical improvement means.

\subsection{Processing time and visual examples}

\begin{table}[t]
\centering\small
\caption{Seconds per image across all 144 main cases. Network time includes initialization, optimization, and output retrieval. Filtering runs on CPU; the network runs on MPS. This is not a hardware-matched speedup comparison.}
\label{tab:runtime}
\begin{tabular}{llrrr}
\toprule
Method & Backend & Mean & Median & Std. dev.\\
\midrule
RUNTIME_ROWS
\bottomrule
\end{tabular}
\end{table}

""" + f"""The network's average denoising time is {statistics.mean(net_times):.2f} seconds per image (Table~\\ref{{tab:runtime}}). A small parameter count does not make this a single-forward-pass method: each output requires a new optimization. The classical filters are much faster on our setup. This cost matters when deciding whether the measured quality gain is useful for a larger image collection. All primary fits use the same network dimensions and update count. Wall-clock times can vary with system load and cache state; we did not isolate a runtime effect of noise type.

For Gaussian $\\sigma=25$, we rank the 24 cases by the network's PSNR minus the Gaussian filter's PSNR. Figure~\\ref{{fig:examples}} shows the lower median case, \\texttt{{{median['image_id']}}} ({median['delta_psnr']:+.2f}~dB), and the smallest-difference case, \\texttt{{{worst['image_id']}}} ({worst['delta_psnr']:+.2f}~dB). This rule was applied to the complete condition rather than selecting only the most favorable output. Every panel uses the same crop and display range; clean references are shown only for comparison.
In the boat crop, the network retains more thin rigging and water texture than the smoother filter outputs. The rafting crop still shows visible grain on skin and in the water, despite sharper boundaries than the Gaussian-filtered result. A higher PSNR does not mean that either output matches the clean reference.

""" + r"""\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{example_median.pdf}\\[-2pt]
\includegraphics[width=\linewidth]{example_worst.pdf}
\caption{Gaussian $\sigma=25$: lower median PSNR difference relative to Gaussian filtering (top) and smallest difference (bottom). Panels are clean, noisy, Gaussian filter, bilateral filter, and ZS-N2N. Display clipping is shared across methods and is not used for numerical scores. Image sources: Kodak image suite.}
\label{fig:examples}
\end{figure}

\subsection{Consistency and optimization length}

\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\caption{Matched eight-image consistency ablation. PSNR difference is full loss minus no consistency. Other settings, noisy inputs, and initialization seeds are shared.}
\label{tab:ablation}
\begin{tabular}{lrrrrr}
\toprule
Noise & Full PSNR & No cons. & $\Delta$ dB & Full sec. & No cons. sec.\\
\midrule
ABLATION_ROWS
\bottomrule
\end{tabular}
\end{table}

""" + f"""Including consistency {consistency_direction}. The paired mean PSNR differences are {ag['delta_psnr']:+.2f}~dB for Gaussian noise and {ap['delta_psnr']:+.2f}~dB for Poisson noise (Table~\\ref{{tab:ablation}}). The ablation also changes computation: without consistency, ordinary updates no longer evaluate the full-resolution branch. {runtime_interpretation}

The PSNR result is therefore not a uniform gain from consistency under our settings. SSIM changes by {ag['full_ssim']-ag['no_consistency_ssim']:+.3f} for Gaussian noise and {ap['full_ssim']-ap['no_consistency_ssim']:+.3f} for Poisson noise. In particular, the small positive Poisson PSNR difference should be considered alongside its SSIM increase. The eight-image, single-seed comparison is too limited to establish that the term is unnecessary in general.

The iteration curves in Figure~\\ref{{fig:iterations}} use post-update outputs from the same trajectories. Between steps 500 and 1,000, the full model's mean PSNR changes by {g_gain:+.2f}~dB for Gaussian noise and {p_gain:+.2f}~dB for Poisson noise on this subset. We report the fixed final budget even when an earlier checkpoint is better for an individual image. These curves describe progress under our settings; they do not establish an optimal stopping rule for new images.

""" + r"""\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{iteration_ablation.pdf}
\caption{Mean PSNR at recorded optimization steps on the fixed eight-image subset. Both loss variants use the same input and initialization seed per case.}
\label{fig:iterations}
\end{figure}

\subsection{Correlated noise as a failure test}

""" + f"""At fixed full-resolution Gaussian variance, increasing the correlated component from $\\rho=0$ to $\\rho=1$ changes \\method{{}} from {corr_start['psnr']:.2f} to {corr_end['psnr']:.2f}~dB ({corr_change:+.2f}~dB; Figure~\\ref{{fig:correlation}}). The reference at zero uses exactly the same eight scenes as the nonzero settings. Filter parameters remain frozen from independent-noise development data.

""" + r"""The paired views explain why this is a useful stress test. Let $A=D_1(\varepsilon_\rho)$ and $B=D_2(\varepsilon_\rho)$. Writing $v=(25/255)^2$ for the input noise variance, the horizontal/vertical covariance is $2\rho v/3$ and the diagonal covariance is $4\rho v/9$. Summing the relevant terms gives
\begin{equation}
 \operatorname{Corr}(A,B)=\frac{12\rho}{9+4\rho}.
\end{equation}
Thus, even though the views use disjoint pixels, their noise correlation reaches $12/13\approx0.923$ at $\rho=1$. Their targets then share much of the input noise. This is a property of our specified noise generator, not a performance guarantee. The intervention also increases downsampled noise variance; only the full-resolution marginal variance is held constant.

\begin{figure}[t]
\centering
\includegraphics[width=.85\linewidth]{correlated_noise.pdf}
\caption{Fixed-variance correlated-noise stress test on eight images. The horizontal axis is the correlated component's variance fraction, not the adjacent-pixel correlation coefficient. All means include the same scenes.}
\label{fig:correlation}
\end{figure}

\FloatBarrier
\section{Discussion and Limitations}
\label{sec:discussion}

The useful tradeoff is a compact model that can adapt to one image without a pretrained denoising dataset, at the cost of per-image optimization. The filter comparisons and loss ablation measure that tradeoff under a fixed implementation. They do not isolate every design choice: hidden width, activation, padding, and optimizer are our declared reproduction choices, and the paper's reported hardware and metric details differ from this setup.

Several limits matter. The benchmark contains 24 center crops, and each image--condition pair has only one noise and initialization realization. Cross-image variation cannot replace a repeat-seed experiment. Synthetic Gaussian and Poisson noise also omit many camera effects. The correlated-noise test challenges one assumption in a controlled way, but it is not a complete camera model. Finally, two classical filters provide accessible reference points, not a comprehensive comparison with current denoisers.

\section{Conclusion and Future Work}
\label{sec:conclusion}

""" + f"""Our reproduction completes the six-condition Kodak evaluation and matched loss, iteration, and correlation studies. It achieves higher mean PSNR than both implemented filters in {wins}/6 conditions, while requiring approximately {statistics.mean(net_times):.1f} seconds per image, including optimization, on the measured setup. The correlation analysis shows why disjoint pixels alone are insufficient to guarantee independent noisy training targets.

The next experiments would repeat noise and initialization seeds, add a second image collection and real noisy observations, and include stronger denoising baselines. A further practical question is whether an image-only stopping rule can reduce runtime without using the unavailable clean target. Testing boundary handling and retaining more fine detail would also help separate implementation choices from the limits of paired downsampling.
"""
    text = text.replace("QUALITY_ROWS", quality_table).replace("RUNTIME_ROWS", runtime_table).replace("ABLATION_ROWS", ablation_table)
    (ROOT / "report/results_text.tex").write_text(text)
    (ROOT / ".build/report_correlation_table.tex").write_text(correlation_table + "\n")
    print("Wrote report abstract and results from audited records")


if __name__ == "__main__":
    write_results()
