"""Download, tune on development images, then run a resumable frozen protocol."""

import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import itertools
import json
import platform
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from zsn2n import DenoiseConfig, denoise
from zsn2n import baselines
from zsn2n.data import (download_berkeley_dev, download_kodak24, load_image,
                        add_noise, add_correlated_noise, sha256_file)
from zsn2n.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def seed_for(*parts):
    return int(digest(parts)[:8], 16)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def records(dataset):
    return json.loads((ROOT / "data/raw" / dataset / "manifest.json").read_text())


def image_from(record, size):
    path = ROOT / "data/raw" / record["dataset"] / Path(record["path"]).name
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Data checksum mismatch: {path}")
    return load_image(path, size)


def prepare():
    for loader in (download_berkeley_dev, download_kodak24):
        data = loader(ROOT / "data/raw")
        portable = [{**item, "path": str(Path(item["path"]).relative_to(ROOT))} for item in data]
        save_json(ROOT / "data/manifests" / (data[0]["dataset"] + ".json"), portable)
        print(f"Prepared {len(data)} {data[0]['dataset']} images", flush=True)


def tune(config):
    destination = ROOT / "configs/baselines.json"
    if destination.exists():
        print("Frozen baseline settings already exist; leaving them unchanged.", flush=True)
        return
    if (ROOT / "results" / config["run_id"] / "run_manifest.json").exists():
        raise RuntimeError("Refusing development retuning after test evaluation has begun")
    rows, selected = [], {}
    for kind, level in config["conditions"]:
        candidates = [("gaussian", {"sigma_spatial": sigma}) for sigma in config["gaussian_grid"]]
        candidates += [("bilateral", {"sigma_spatial": spatial, "sigma_color": color})
                       for spatial, color in itertools.product(config["bilateral_spatial_grid"], config["bilateral_color_grid"])]
        scores = {method + json.dumps(params, sort_keys=True): [] for method, params in candidates}
        for record in records("berkeley_dev"):
            clean = image_from(record, config["crop_size"])
            noise_seed = seed_for("dev", record["id"], kind, level, 0)
            noisy = add_noise(clean, kind, level, noise_seed)
            for method, params in candidates:
                started = time.perf_counter()
                output = getattr(baselines, method)(noisy, **params)
                elapsed = time.perf_counter() - started
                quality = evaluate(clean, output)
                scores[method + json.dumps(params, sort_keys=True)].append(quality["psnr"])
                rows.append({"image_id": record["id"], "noise": kind, "level": level,
                             "noise_seed": noise_seed, "method": method, "parameters": params,
                             **quality, "seconds": elapsed})
        key = f"{kind}-{level}"
        selected[key] = {}
        for method in ("gaussian", "bilateral"):
            choices = [(float(np.mean(scores[name + json.dumps(params, sort_keys=True)])), params)
                       for name, params in candidates if name == method]
            score, params = max(choices, key=lambda pair: pair[0])
            selected[key][method] = {"parameters": params, "dev_mean_psnr": score}
        print(key, json.dumps(selected[key]), flush=True)
    save_json(ROOT / "results/development/baseline_search.json", rows)
    save_json(destination, {"protocol_sha256": digest(config), "selection": "maximum mean raw PSNR over six fixed Berkeley development images, per condition", "settings": selected})


def source_snapshot():
    paths = sorted([*ROOT.glob("src/zsn2n/*.py"), *ROOT.glob("scripts/*.py")])
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}


def setup_run(config):
    folder = ROOT / "results" / config["run_id"]
    baseline = json.loads((ROOT / "configs/baselines.json").read_text())
    if baseline["protocol_sha256"] != digest(config):
        raise ValueError("Protocol changed after baseline tuning")
    fingerprint = digest({"protocol": config, "baselines": baseline})
    manifest_path = folder / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["config_sha256"] != fingerprint:
            raise ValueError("Cannot resume with a changed configuration")
        for name, sha in manifest["source_sha256"].items():
            if sha256_file(ROOT / name) != sha:
                raise ValueError(f"Source changed during a frozen run: {name}")
    else:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        manifest = {"run_id": config["run_id"], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "config_sha256": fingerprint, "protocol": config, "baseline_settings": baseline,
                    "source_sha256": source_snapshot(), "git_revision": revision.stdout.strip() or None,
                    "hardware": "Apple M4 Max; 36 GiB unified memory; 14 logical CPU cores",
                    "platform": platform.platform(), "python": platform.python_version(),
                    "versions": {p: importlib.metadata.version(p) for p in ("torch", "numpy", "scipy", "scikit-image", "pillow")},
                    "torch_threads": torch.get_num_threads(), "warmup": "10 development-image steps per process, outside recorded times",
                    "timing": "Network: initialization, transfer, optimization, checkpoint extraction and final inference on MPS, synchronized. Baselines: filtering on CPU. Excludes decoding, noise, metrics, and saving. No concurrent GPU jobs.",
                    "metric_convention": "RGB, float outputs without clipping; range 1; SSIM Gaussian sigma 1.5, population covariance"}
        save_json(manifest_path, manifest)
    return folder, baseline, fingerprint


def run(config, stage):
    folder, baseline, fingerprint = setup_run(config)
    dev = image_from(records("berkeley_dev")[0], config["crop_size"])
    denoise(add_noise(dev, "gaussian", 25, 98765), DenoiseConfig(**{**config["network"], "steps": 10}, seed=98765))
    items = records("kodak24")
    if stage != "main":
        items = [record for record in items if record["id"] in config["ablation_ids"]]
    conditions = config["conditions"] if stage == "main" else config["ablation_conditions"]
    if stage == "correlated":
        conditions = [["gaussian", 25]]
    rhos = config["correlation_rhos"] if stage == "correlated" else [0]
    cases = list(itertools.product(conditions, config["seed_labels"], items, rhos))
    for index, ((kind, level), seed_label, record, rho) in enumerate(cases, 1):
        case_id = f"{stage}_{record['id']}_{kind}-{level}_s{seed_label}_rho{rho:g}"
        case_path = folder / "cases" / (case_id + ".json")
        if case_path.exists():
            existing = json.loads(case_path.read_text())
            if existing["status"] == "completed" and existing["config_sha256"] == fingerprint:
                continue
        noise_seed = seed_for("test", record["id"], kind, level, seed_label)
        init_seed = seed_for("init", record["id"], kind, level, seed_label)
        clean = image_from(record, config["crop_size"])
        noisy = add_correlated_noise(clean, level, rho, noise_seed) if stage == "correlated" else add_noise(clean, kind, level, noise_seed)
        case = {"case_id": case_id, "stage": stage, "dataset": "kodak24", "image_id": record["id"],
                "source_sha256": record["sha256"], "source_url": record["source_url"],
                "crop": {"top": (record["height"] - config["crop_size"]) // 2, "left": (record["width"] - config["crop_size"]) // 2, "height": config["crop_size"], "width": config["crop_size"]},
                "noise": kind, "level": level, "rho": rho, "seed_label": seed_label,
                "noise_seed": noise_seed, "init_seed": init_seed, "config_sha256": fingerprint,
                "noisy_sha256": hashlib.sha256(noisy.tobytes()).hexdigest(), "scores": [], "checkpoints": []}
        arrays = {"clean": clean, "noisy": noisy}
        try:
            if stage != "ablation":
                case["scores"].append({"method": "noisy", **evaluate(clean, noisy), "seconds": 0.0, "device": "cpu", "step": 0})
                for method in ("gaussian", "bilateral"):
                    params = baseline["settings"][f"{kind}-{level}"][method]["parameters"]
                    started = time.perf_counter()
                    output = getattr(baselines, method)(noisy, **params)
                    elapsed = time.perf_counter() - started
                    arrays[method] = output
                    case["scores"].append({"method": method, **evaluate(clean, output), "seconds": elapsed, "device": "cpu", "step": 0, "parameters": params})
            network = DenoiseConfig(**config["network"], seed=init_seed)
            method = "zsn2n"
            if stage == "ablation":
                network = replace(network, consistency_weight=0.0)
                method = "no_consistency"
            result = denoise(noisy, network, checkpoint_steps=config["checkpoints"])
            arrays[method] = result.output
            case["network"] = asdict(network)
            case["parameter_count"] = result.parameter_count
            case["scores"].append({"method": method, **evaluate(clean, result.output), "seconds": result.elapsed_seconds, "device": result.device, "step": network.steps})
            for cp in result.checkpoints:
                case["checkpoints"].append({"method": method, "step": cp.step, "seconds": cp.elapsed_seconds,
                                            "loss": cp.loss, "residual_loss": cp.residual_loss, "consistency_loss": cp.consistency_loss,
                                            "learning_rate": cp.learning_rate, **evaluate(clean, cp.output)})
            array_path = folder / "arrays" / (case_id + ".npz")
            array_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(array_path, **arrays)
            case["arrays_path"] = str(array_path.relative_to(ROOT))
            case["status"] = "completed"
            save_json(case_path, case)
            print(f"{stage} {index}/{len(cases)} {case_id} PSNR={case['scores'][-1]['psnr']:.3f} time={result.elapsed_seconds:.2f}s", flush=True)
        except Exception as error:
            case["status"], case["error"] = "failed", repr(error)
            save_json(case_path, case)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "tune", "main", "ablation", "correlated", "all"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text())
    if args.action in ("prepare", "all"):
        prepare()
    if args.action in ("tune", "all"):
        tune(protocol)
    for selected_stage in ("main", "ablation", "correlated"):
        if args.action in (selected_stage, "all"):
            run(protocol, selected_stage)
