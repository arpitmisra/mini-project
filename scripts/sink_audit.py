"""Bounded attention-sink audit for the frozen pretrained DINOv2 baseline.

Measures, for every block and head, the mean share of attention that patch
queries send to the CLS key (A[:, 1:, 0]), on the first N scans of each class
folder in one local split, plus random-noise controls. No training, no download
of the dataset. Writes outputs/sink-audit/summary.json and per_image.csv.

    python scripts/sink_audit.py data/OCT2017 --per-class 50
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oct_dinov2_mlx.config import load_config  # noqa: E402
from oct_dinov2_mlx.demo import select_scans  # noqa: E402
from oct_dinov2_mlx.inspection import forward_inspection, layer_summary  # noqa: E402
from oct_dinov2_mlx.preprocessing import preprocess  # noqa: E402

EVEN = 1 / 257


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--noise", type=int, default=10, help="Random-noise control images")
    parser.add_argument("--normalization", default="imagenet", choices=("imagenet", "unit"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/sink-audit"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(ROOT / "configs/smoke_test.yaml", args.dataset)
    config["model"]["allow_download"] = not args.offline
    from oct_dinov2_mlx.pretrained import PretrainedExtractor
    extractor = PretrainedExtractor(config["model"], device="cpu")
    settings = dict(config["preprocessing"], normalization=args.normalization)
    items = [(label, path.name, lambda p=path: Image.open(p).convert("RGB"))
             for label, _, path in select_scans(config["dataset"]["local_path"], args.split, args.per_class)]
    items += [("NOISE", f"noise-seed-{s}", lambda s=s: Image.fromarray(
        np.random.default_rng(s).integers(0, 256, (280, 350, 3), dtype=np.uint8))) for s in range(args.noise)]
    rows, start = [], time.perf_counter()
    for k, (label, name, load) in enumerate(items):
        x = preprocess(load(), **settings)[None]
        result = forward_inspection(extractor, x, 11, "torch")
        a = result["all_attention"][0]
        np.testing.assert_allclose(a.sum(-1), 1, atol=2e-5)
        s = layer_summary(a)
        rows.append({"label": label, "file": name, "patient": name.split("-")[1] if label != "NOISE" else name,
                     "patch_to_cls": s["layer_patch_to_cls"].mean(-1), "patch_to_cls_heads": s["layer_patch_to_cls"],
                     "cls_top10": np.sort(s["layer_cls_to_patch"].mean(1), -1)[:, ::-1][:, :10].sum(-1),
                     "entropy": s["layer_entropy"].mean(-1)})
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(items)} images", flush=True)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["label", "file", "patient"] + [f"block{L + 1}_patch_to_cls_x_even" for L in range(12)])
        for r in rows:
            w.writerow([r["label"], r["file"], r["patient"]] + [f"{v / EVEN:.4f}" for v in r["patch_to_cls"]])
    summary = {"definition": "patch_to_cls = mean over 6 heads and 256 patch queries of A[query, CLS]; "
                             "x_even divides by an even share 1/257. cls_top10 = share of CLS-query attention on its 10 "
                             "strongest patch keys (head-averaged).",
               "split": args.split, "per_class_requested": args.per_class, "normalization": args.normalization,
               "model": config["model"]["repo_id"], "revision": config["model"]["revision"],
               "seconds": time.perf_counter() - start, "groups": {}}
    for label in dict.fromkeys(r["label"] for r in rows):
        g = [r for r in rows if r["label"] == label]
        p = np.stack([r["patch_to_cls"] for r in g]) / EVEN
        heads = np.stack([r["patch_to_cls_heads"] for r in g]) / EVEN
        summary["groups"][label] = {
            "images": len(g), "distinct_patient_ids": len({r["patient"] for r in g}),
            "patch_to_cls_x_even": {"median": np.median(p, 0).round(2).tolist(), "q25": np.percentile(p, 25, 0).round(2).tolist(),
                                    "q75": np.percentile(p, 75, 0).round(2).tolist(), "min": p.min(0).round(2).tolist(),
                                    "max": p.max(0).round(2).tolist()},
            "patch_to_cls_percent_median": (np.median(p, 0) * EVEN * 100).round(2).tolist(),
            "max_single_head_x_even_median": np.median(heads.max(-1), 0).round(1).tolist(),
            "cls_top10_share_median": np.median(np.stack([r["cls_top10"] for r in g]), 0).round(3).tolist(),
            "entropy_median": np.median(np.stack([r["entropy"] for r in g]), 0).round(3).tolist()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: {"n": v["images"], "patients": v["distinct_patient_ids"],
                          "median_x_even": v["patch_to_cls_x_even"]["median"]} for k, v in summary["groups"].items()}, indent=1))
    print(f"Saved: {out / 'summary.json'} and per_image.csv ({summary['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
