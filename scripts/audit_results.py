"""Validate saved experiment evidence without running or modifying a denoiser."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.signal import convolve2d
from skimage.metrics import structural_similarity


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COUNTS = {"main": 144, "ablation": 16, "correlated": 24}
KODAK_IDS = tuple(f"kodim{index:02d}" for index in range(1, 25))
TOLERANCE = 1e-8


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def seed_for(*parts):
    return int(digest(parts)[:8], 16)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_number(value, label, minimum=None):
    require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{label}: not numeric")
    require(math.isfinite(value), f"{label}: not finite")
    if minimum is not None:
        require(value >= minimum, f"{label}: below {minimum}")


def close(actual, expected, label):
    check_number(actual, label)
    check_number(expected, f"{label} reference")
    error = abs(actual - expected)
    require(error <= TOLERANCE, f"{label}: {actual!r} != {expected!r}; error={error:.12g}")
    return error


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    require(result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr.decode().strip()}")
    return result.stdout


def expected_cases(config):
    cases = {}
    counts = Counter()
    require(config["run_id"] == "kodak24-v1", "This audit targets kodak24-v1")
    require(config["crop_size"] == 256, "Expected 256-by-256 center crops")
    require(len(config["ablation_ids"]) == len(set(config["ablation_ids"])), "Duplicate ablation IDs")
    require(set(config["ablation_ids"]) <= set(KODAK_IDS), "Unknown ablation image ID")
    for stage in EXPECTED_COUNTS:
        ids = KODAK_IDS if stage == "main" else config["ablation_ids"]
        conditions = config["conditions"] if stage == "main" else config["ablation_conditions"]
        if stage == "correlated":
            conditions = [["gaussian", 25]]
        rhos = config["correlation_rhos"] if stage == "correlated" else [0]
        for (kind, level), seed_label, image_id, rho in itertools.product(
            conditions, config["seed_labels"], ids, rhos
        ):
            case_id = f"{stage}_{image_id}_{kind}-{level}_s{seed_label}_rho{rho:g}"
            require(case_id not in cases, f"Duplicate expected case: {case_id}")
            cases[case_id] = {
                "case_id": case_id, "stage": stage, "dataset": "kodak24",
                "image_id": image_id, "noise": kind, "level": level,
                "seed_label": seed_label, "rho": rho,
                "noise_seed": seed_for("test", image_id, kind, level, seed_label),
                "init_seed": seed_for("init", image_id, kind, level, seed_label),
            }
            counts[stage] += 1
    require(dict(counts) == EXPECTED_COUNTS, f"Unexpected protocol case counts: {dict(counts)}")
    return cases


def regenerate_noise(clean, case):
    rng = np.random.default_rng(case["noise_seed"])
    level = case["level"]
    if case["stage"] == "correlated":
        rho = case["rho"]
        white = rng.standard_normal(clean.shape)
        kernel = np.outer([1.0, 2.0, 1.0], [1.0, 2.0, 1.0])
        kernel /= np.sqrt(np.sum(kernel * kernel))
        canvas = rng.standard_normal((clean.shape[0] + 2, clean.shape[1] + 2, 3))
        spatial = np.stack([
            convolve2d(canvas[:, :, channel], kernel, mode="valid") for channel in range(3)
        ], axis=-1)
        output = clean + (level / 255) * (np.sqrt(1 - rho) * white + np.sqrt(rho) * spatial)
    elif case["noise"] == "gaussian":
        output = clean + rng.standard_normal(clean.shape) * (level / 255)
    elif case["noise"] == "poisson":
        output = rng.poisson(clean.astype(np.float64) * level) / level
    else:
        raise ValueError(f"Unknown noise type: {case['noise']}")
    return np.asarray(output, dtype=np.float32)


def metrics(clean, output):
    reference = clean.astype(np.float64)
    prediction = output.astype(np.float64)
    mse = float(np.mean((reference - prediction) ** 2))
    require(mse > 0, "Zero MSE cannot match the finite metric records required by this run")
    return {
        "psnr": float(-10 * np.log10(mse)),
        "ssim": float(structural_similarity(
            reference, prediction, data_range=1.0, channel_axis=-1,
            gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
        )),
    }


def audit(config_path, partial):
    report = {
        "run_id": "kodak24-v1",
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "status": "fail",
        "partial_requested": partial,
        "metric_absolute_tolerance": TOLERANCE,
        "errors": [],
        "expected_counts": EXPECTED_COUNTS,
        "expected_total": sum(EXPECTED_COUNTS.values()),
        "observed_counts": {stage: 0 for stage in EXPECTED_COUNTS},
        "validated_counts": {stage: 0 for stage in EXPECTED_COUNTS},
        "validated_case_ids": [],
        "missing_case_ids": [],
        "unexpected_case_ids": [],
        "pending_pair_checks": [],
        "max_metric_absolute_error": {"psnr": 0.0, "ssim": 0.0},
        "checks": {},
        "scope": "Saved final arrays, metadata, hashes, noise, metrics, and paired comparisons; no optimization is rerun. Intermediate checkpoint image metrics cannot be recomputed because those images were not saved.",
    }

    def check(name, function):
        try:
            value = function()
            report["checks"][name] = "pass"
            return value
        except Exception as error:
            report["checks"][name] = "fail"
            report["errors"].append({"check": name, "error": str(error)})
            return None

    folder = ROOT / "results/kodak24-v1"
    try:
        config = read_json(config_path)
        expected = expected_cases(config)
        manifest = read_json(folder / "run_manifest.json")
        baseline = read_json(ROOT / "configs/baselines.json")
    except Exception as error:
        report["errors"].append({"check": "required_inputs", "error": str(error)})
        return report

    fingerprint = digest({"protocol": config, "baselines": baseline})
    report["config_sha256"] = fingerprint
    report["git_initial_revision"] = manifest.get("git_revision")
    report["auditor_sha256"] = sha256(Path(__file__))

    def check_protocol():
        require(manifest["run_id"] == config["run_id"], "Run ID mismatch")
        require(manifest["protocol"] == config, "Current protocol differs from the frozen protocol")
        require(baseline["protocol_sha256"] == digest(config), "Baseline tuning protocol mismatch")
        require(manifest["baseline_settings"] == baseline, "Frozen baseline settings changed")
        require(manifest["config_sha256"] == fingerprint, "Combined configuration fingerprint mismatch")
    check("frozen_protocol", check_protocol)

    def check_sources():
        expected_source_paths = {"scripts/run_experiments.py"}
        expected_source_paths.update(str(path.relative_to(ROOT)) for path in (ROOT / "src/zsn2n").glob("*.py"))
        require(set(manifest["source_sha256"]) == expected_source_paths, "Frozen core source inventory mismatch")
        for name, expected_hash in manifest["source_sha256"].items():
            require(sha256(ROOT / name) == expected_hash, f"Current source changed: {name}")
    check("frozen_source_hashes", check_sources)

    def check_revision():
        revision = manifest["git_revision"]
        require(isinstance(revision, str) and len(revision) == 40, "Missing full initial commit SHA")
        git("cat-file", "-e", f"{revision}^{{commit}}")
        # A fresh reproduction can start at any committed revision, not only
        # the repository's first commit. Its frozen files must match that commit.
        git("merge-base", "--is-ancestor", revision, "HEAD")
        for name, expected_hash in manifest["source_sha256"].items():
            committed_hash = hashlib.sha256(git("show", f"{revision}:{name}")).hexdigest()
            require(committed_hash == expected_hash, f"Frozen source differs from initial revision: {name}")
        committed_protocol = json.loads(git("show", f"{revision}:configs/experiment.json"))
        require(committed_protocol == config, "Protocol differs from initial committed protocol")
        report["current_git_revision"] = git("rev-parse", "HEAD").decode().strip()
    check("initial_git_revision", check_revision)

    def check_environment():
        current = {name: importlib.metadata.version(name) for name in manifest["versions"]}
        report["current_versions"] = current
        require(current == manifest["versions"], "Installed package versions differ from the recorded run")
        require(platform.python_version() == manifest["python"], "Python version differs from recorded run")
        require(platform.platform() == manifest["platform"], "Operating system/platform differs from recorded run")
    check("environment_versions", check_environment)

    crops = {}
    image_records = {}

    def check_dataset():
        portable = read_json(ROOT / "data/manifests/kodak24.json")
        raw = read_json(ROOT / "data/raw/kodak24/manifest.json")
        require(len(portable) == 24 and len(raw) == 24, "Expected 24 source image records")
        portable_ids = [item["id"] for item in portable]
        raw_ids = [item["id"] for item in raw]
        require(set(portable_ids) == set(KODAK_IDS) and len(set(portable_ids)) == 24, "Portable manifest IDs mismatch")
        require(set(raw_ids) == set(KODAK_IDS) and len(set(raw_ids)) == 24, "Raw manifest IDs mismatch")
        raw_by_id = {item["id"]: item for item in raw}
        for record in portable:
            image_id = record["id"]
            raw_record = raw_by_id[image_id]
            for field in ("dataset", "split", "sha256", "source_url", "width", "height"):
                require(record[field] == raw_record[field], f"Data manifests disagree: {image_id}/{field}")
            require(record["dataset"] == "kodak24" and record["split"] == "test", f"Wrong dataset/split: {image_id}")
            path = ROOT / "data/raw/kodak24" / f"{image_id}.png"
            require(record["path"] == str(path.relative_to(ROOT)), f"Unexpected portable source path: {image_id}")
            require(Path(raw_record["path"]).name == path.name, f"Unexpected raw source path: {image_id}")
            require(sha256(path) == record["sha256"], f"Source image checksum mismatch: {image_id}")
            with Image.open(path) as image:
                require(image.mode == "RGB", f"Source image is not RGB: {image_id}")
                require(image.size == (record["width"], record["height"]), f"Source dimensions mismatch: {image_id}")
                full = np.asarray(image, dtype=np.float32) / np.float32(255)
            top, left = (full.shape[0] - 256) // 2, (full.shape[1] - 256) // 2
            crop = np.ascontiguousarray(full[top:top + 256, left:left + 256])
            require(crop.shape == (256, 256, 3), f"Source crop is too small: {image_id}")
            crops[image_id] = crop
            image_records[image_id] = record
    check("dataset_manifests_and_source_hashes", check_dataset)

    paths = {path.stem: path for path in (folder / "cases").glob("*.json")}
    report["observed_total"] = len(paths)
    report["missing_case_ids"] = sorted(set(expected) - set(paths))
    report["unexpected_case_ids"] = sorted(set(paths) - set(expected))
    if report["unexpected_case_ids"]:
        report["errors"].append({"check": "case_inventory", "error": "Unexpected case JSON files present"})
    loaded_cases = {}

    def check_case(case_id):
        wanted = expected[case_id]
        case = read_json(paths[case_id])
        require(case["status"] == "completed", f"Case status is {case['status']!r}")
        for key, value in wanted.items():
            require(case[key] == value, f"Metadata mismatch: {key}")
        require(case["config_sha256"] == fingerprint, "Case configuration fingerprint mismatch")
        record = image_records[wanted["image_id"]]
        clean = crops[wanted["image_id"]]
        require(case["source_sha256"] == record["sha256"], "Case source checksum mismatch")
        require(case["source_url"] == record["source_url"], "Case source URL mismatch")
        require(case["crop"] == {
            "top": (record["height"] - 256) // 2, "left": (record["width"] - 256) // 2,
            "height": 256, "width": 256,
        }, "Case crop coordinates mismatch")
        method = "no_consistency" if wanted["stage"] == "ablation" else "zsn2n"
        expected_methods = {method} if wanted["stage"] == "ablation" else {"noisy", "gaussian", "bilateral", method}
        score_methods = [row["method"] for row in case["scores"]]
        require(len(score_methods) == len(expected_methods) and set(score_methods) == expected_methods, "Score method inventory mismatch")
        scores = {row["method"]: row for row in case["scores"]}
        array_path = folder / "arrays" / f"{case_id}.npz"
        require(case["arrays_path"] == str(array_path.relative_to(ROOT)), "Unexpected NPZ path")
        require(array_path.is_file(), "Saved NPZ is missing")
        with np.load(array_path, allow_pickle=False) as archive:
            expected_arrays = expected_methods | {"clean", "noisy"}
            require(set(archive.files) == expected_arrays and len(archive.files) == len(expected_arrays), "NPZ array inventory mismatch")
            arrays = {name: archive[name] for name in archive.files}
        for name, array in arrays.items():
            require(array.shape == (256, 256, 3), f"Wrong array shape: {name}")
            require(array.dtype == np.dtype("float32"), f"Wrong array dtype: {name}")
            require(np.isfinite(array).all(), f"Non-finite array: {name}")
        require(np.array_equal(arrays["clean"], clean), "Saved clean image differs from its source crop")
        require(hashlib.sha256(arrays["noisy"].tobytes()).hexdigest() == case["noisy_sha256"], "Noisy array checksum mismatch")
        require(np.array_equal(arrays["noisy"], regenerate_noise(clean, wanted)), "Noisy array differs from regenerated noise")
        network = {**config["network"], "seed": wanted["init_seed"]}
        if wanted["stage"] == "ablation":
            network["consistency_weight"] = 0.0
        require(case["network"] == network, "Network settings mismatch")
        width = network["hidden_channels"]
        require(case["parameter_count"] == 9 * width * width + 32 * width + 3, "Parameter count mismatch")
        for name, score in scores.items():
            recomputed = metrics(clean, arrays[name])
            for metric, value in recomputed.items():
                error = close(score[metric], value, f"{name}/{metric}")
                report["max_metric_absolute_error"][metric] = max(report["max_metric_absolute_error"][metric], error)
            check_number(score["seconds"], f"{name}/seconds", minimum=0)
            require(score["step"] == (network["steps"] if name == method else 0), f"Wrong recorded step: {name}")
            require(score["device"] == (network["device"] if name == method else "cpu"), f"Wrong recorded device: {name}")
            if name in {"gaussian", "bilateral"}:
                selected = baseline["settings"][f"{wanted['noise']}-{wanted['level']}"][name]["parameters"]
                require(score["parameters"] == selected, f"Baseline parameters changed: {name}")
        checkpoints = case["checkpoints"]
        expected_steps = sorted(set(config["checkpoints"]) | {network["steps"]})
        require([cp["step"] for cp in checkpoints] == expected_steps, "Checkpoint step inventory mismatch")
        previous_time = -1.0
        for cp in checkpoints:
            require(cp["method"] == method, "Checkpoint method mismatch")
            for key in ("psnr", "ssim", "seconds", "loss", "residual_loss", "consistency_loss", "learning_rate"):
                check_number(cp[key], f"checkpoint {cp['step']}/{key}")
            require(previous_time <= cp["seconds"] <= scores[method]["seconds"] + TOLERANCE, "Checkpoint times are not ordered within total runtime")
            previous_time = cp["seconds"]
            require(min(cp["seconds"], cp["loss"], cp["residual_loss"], cp["consistency_loss"]) >= 0, "Negative time or loss")
            close(cp["loss"], cp["residual_loss"] + network["consistency_weight"] * cp["consistency_loss"], "Checkpoint loss composition")
            scheduled_lr = network["learning_rate"] * network["lr_gamma"] ** (cp["step"] // network["lr_step"])
            close(cp["learning_rate"], scheduled_lr, "Checkpoint next-update learning rate")
            if method == "no_consistency":
                close(cp["consistency_loss"], 0.0, "Removed consistency loss")
        for metric in ("psnr", "ssim"):
            close(checkpoints[-1][metric], scores[method][metric], f"Final checkpoint/{metric}")
        loaded_cases[case_id] = case

    for case_id in sorted(set(expected) & set(paths)):
        stage = expected[case_id]["stage"]
        report["observed_counts"][stage] += 1
        if check(f"case:{case_id}", lambda case_id=case_id: check_case(case_id)) is None:
            if report["checks"][f"case:{case_id}"] != "pass":
                continue
        report["validated_counts"][stage] += 1
        report["validated_case_ids"].append(case_id)

    paired_counts = {"ablation": 0, "correlated": 0}
    for case_id, case in loaded_cases.items():
        if case["stage"] == "main":
            continue
        reference_id = f"main_{case['image_id']}_{case['noise']}-{case['level']}_s{case['seed_label']}_rho0"
        if reference_id not in loaded_cases:
            report["pending_pair_checks"].append({"case_id": case_id, "reference_id": reference_id})
            continue

        def check_pair(case=case, reference=loaded_cases[reference_id]):
            for key in ("source_sha256", "crop", "noise_seed", "init_seed", "config_sha256"):
                require(case[key] == reference[key], f"Paired {key} differs")
            if case["stage"] == "ablation":
                require(case["noisy_sha256"] == reference["noisy_sha256"], "Paired ablation noisy hashes differ")
        check(f"pair:{case_id}", check_pair)
        if report["checks"][f"pair:{case_id}"] == "pass":
            paired_counts[case["stage"]] += 1
    report["validated_pair_counts"] = paired_counts
    report["validated_total"] = len(report["validated_case_ids"])
    report["missing_total"] = len(report["missing_case_ids"])
    report["unexpected_total"] = len(report["unexpected_case_ids"])
    if report["errors"]:
        report["status"] = "fail"
    elif report["missing_case_ids"] or report["pending_pair_checks"] or report["validated_total"] != 184:
        report["status"] = "incomplete"
    else:
        require(paired_counts == {"ablation": 16, "correlated": 24}, "Incomplete pairing validation")
        report["status"] = "pass"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--partial", action="store_true", help="Allow missing cases for an early audit; the report remains incomplete")
    args = parser.parse_args()
    report = audit(args.config, args.partial)
    output = ROOT / "results/kodak24-v1/audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({
        "status": report["status"], "validated": report.get("validated_total", 0),
        "expected": 184, "missing": report.get("missing_total"),
        "errors": len(report["errors"]), "report": str(output),
    }))
    if report["status"] == "fail":
        return 1
    if report["status"] == "incomplete" and not args.partial:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
