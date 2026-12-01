# Reproducing the experiments

The recorded configuration uses Python 3.12 and PyTorch on Apple Silicon's MPS backend. The model also supports CPU execution through `DenoiseConfig(device="cpu")`, but the published timing experiment uses MPS. A backend change is a new experiment, not a reproduction of the recorded speed.

## Environment and data

From the repository root:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_experiments.py prepare
```

The data command downloads 24 Kodak test images and six Berkeley development images. Original image files are not committed. The portable manifests in `data/manifests/` retain source URLs and SHA-256 hashes. All methods use the same centered 256×256 RGB crop and the same floating-point noisy input for each case.

`configs/experiment.json` defines the protocol. `configs/baselines.json` contains the condition-specific filter settings selected on the development images; `results/development/baseline_search.json` records the full search. Reusing these settings avoids another development search. The `tune` command leaves an existing frozen settings file unchanged.

## Run the frozen protocol

The repository includes measured case records. Float output arrays stay local because of their size. To rerun from a fresh clone, first move the supplied records aside, preserving them for comparison:

```sh
mv results/kodak24-v1 results/reference-kodak24-v1
.venv/bin/python scripts/run_experiments.py all
.venv/bin/python scripts/audit_results.py
.venv/bin/python scripts/summarize_results.py
```

The three evaluation stages can also run separately with `main`, `ablation`, and `correlated` in place of `all`. They require a frozen baseline settings file. A complete run contains 144 main cases, 16 fits without consistency, and 24 additional correlated-noise fits. Correlation weight zero reuses the matching eight main cases. Checkpoints at 100, 250, 500, and 1,000 steps come from the same optimization trajectory.

On the machine used here, allow roughly an hour for the network fits; consult the recorded per-case times for actual measurements. MPS seeds are fixed but bitwise-identical GPU outputs are not guaranteed across software or hardware versions.

## Resume and inspect

After an interruption on the same computer and environment, rerun the same command. It skips completed case JSON records and verifies the protocol and recorded source hashes. A completed JSON file alone is not proof that its large local array file still exists. Run the independent audit before trusting the result. If an array is lost, archive its case JSON and rerun that stage to recreate the case; keep the old evidence when comparing numerical differences.

The audit independently reconstructs source crops and noise, checks the full expected matrix, reads float arrays, recomputes PSNR/SSIM, checks source and configuration hashes, and verifies paired ablation seeds. It writes `audit.json` with `pass`, `fail`, or `incomplete`. Partial progress can be checked with `--partial`; that option never turns an incomplete matrix into a passing audit.

## Outputs

- `results/kodak24-v1/cases/`: complete per-case records, including seeds, hashes, scores, timing, and checkpoints.
- `results/kodak24-v1/arrays/`: local float clean/noisy/output arrays; ignored by Git.
- `results/kodak24-v1/per_image.csv` and `checkpoints.csv`: tabular measurements.
- `results/kodak24-v1/summary.json`: means, cross-image variation, paired differences, ablations, and counts.
- `figures/`: scientific plots, matched examples, and example-selection metadata.
- `report/`: editable LaTeX source; the final PDF is under `output/pdf/`.
- `presentation/`: talk outline, speaker notes, and the verified native Google Slides link.

Primary metrics use unclipped floating-point predictions. PNG figures clip pixels only for display. A result table should never mix those two conventions. The one-seed protocol measures variation across scenes; it does not measure repeat-seed uncertainty.

## Build the report

With TeX Live and `latexmk` installed:

```sh
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The official NeurIPS 2026 style is included unchanged. The report identifies itself as a CSE 455 course project. Confirm the team's actual contribution statement before submission.
