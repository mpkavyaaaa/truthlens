import os
import json
import time
from pathlib import Path

import requests

# -------- CONFIG --------

BACKEND_URL = "http://localhost:8000/api/detect"

# Root is the folder where this script lives
EVAL_ROOT = Path(__file__).resolve().parent
REAL_DIR = EVAL_ROOT / "real"
FAKE_DIR = EVAL_ROOT / "fake"

MEDIA_TYPE = "image"

OUTPUT_CSV = EVAL_ROOT / "results.csv"
OUTPUT_JSONL = EVAL_ROOT / "results.jsonl"


def iter_images(label: str, folder: Path):
    if not folder.exists():
        return
    for fname in sorted(os.listdir(folder)):
        fpath = folder / fname
        if not fpath.is_file():
            continue
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        yield label, fpath


def call_backend(label: str, path: Path):
    with open(path, "rb") as f:
        files = {
            "file": (path.name, f, "application/octet-stream"),
        }
        data = {
            "media_type": MEDIA_TYPE,
        }
        resp = requests.post(BACKEND_URL, data=data, files=files, timeout=60)
    resp.raise_for_status()
    j = resp.json()
    return {
        "file": str(path),
        "label": label,  # "real" or "fake"
        "fake_score": j.get("fake_score", None),
        "real_score": j.get("real_score", None),
        "verdict": j.get("verdict", ""),
        "raw": j,
    }


def main():
    all_results = []

    print("Collecting images...")
    real_items = list(iter_images("real", REAL_DIR))
    fake_items = list(iter_images("fake", FAKE_DIR))
    items = real_items + fake_items
    print(f"Total images: {len(items)} (real={len(real_items)}, fake={len(fake_items)})")

    if not items:
        print("No images found in 'real' or 'fake' folders. Add some images and rerun.")
        return

    # Call backend for each image
    for idx, (label, path) in enumerate(items, start=1):
        print(f"[{idx}/{len(items)}] Sending: {path.name} (label={label})")
        try:
            result = call_backend(label, path)
            all_results.append(result)
        except Exception as e:
            print(f"  ERROR on {path}: {e}")
        time.sleep(0.1)  # small delay to not spam

    # Save raw logs
    print(f"Writing JSONL to {OUTPUT_JSONL}")
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as jf:
        for r in all_results:
            jf.write(json.dumps(r) + "\n")

    print(f"Writing CSV to {OUTPUT_CSV}")
    with open(OUTPUT_CSV, "w", encoding="utf-8") as cf:
        cf.write("file,label,fake_score,real_score,verdict\n")
        for r in all_results:
            cf.write(f"{r['file']},{r['label']},{r['fake_score']},{r['real_score']},{r['verdict']}\n")

    # Compute metrics
    total = len(all_results)
    if total == 0:
        print("No results, check your folders / backend.")
        return

    def is_pred_fake(verdict: str):
        return "ai" in verdict.lower()

    def is_pred_real(verdict: str):
        return "real" in verdict.lower()

    correct = 0
    correct_real = 0
    correct_fake = 0
    n_real = 0
    n_fake = 0

    for r in all_results:
        true_label = r["label"]
        verdict = r["verdict"]

        if true_label == "real":
            n_real += 1
            if is_pred_real(verdict):
                correct_real += 1
                correct += 1
        elif true_label == "fake":
            n_fake += 1
            if is_pred_fake(verdict):
                correct_fake += 1
                correct += 1

    overall_acc = correct / total if total else 0.0
    real_acc = correct_real / n_real if n_real else 0.0
    fake_acc = correct_fake / n_fake if n_fake else 0.0

    print("\n========== EVAL SUMMARY ==========")
    print(f"Total images    : {total}")
    print(f"Real images     : {n_real}")
    print(f"Fake images     : {n_fake}")
    print("----------------------------------")
    print(f"Overall accuracy: {overall_acc * 100:.1f}%")
    print(f"Real accuracy   : {real_acc * 100:.1f}%")
    print(f"Fake accuracy   : {fake_acc * 100:.1f}%")
    print("==================================")

    print("\n[Dashboard]")
    print(f"Accuracy ~ {overall_acc * 100:.1f}%  |  Real: {real_acc * 100:.1f}%  |  Fake: {fake_acc * 100:.1f}%")
    print("Thresholds are currently: fake>=0.7 -> AI, fake<=0.3 & real>=0.6 -> Real.\n")


if __name__ == "__main__":
    main()
