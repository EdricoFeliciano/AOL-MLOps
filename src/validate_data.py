import argparse
import os
import sys
from PIL import Image

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate(dataset_dir: str):
    if not os.path.exists(dataset_dir):
        print(f"[ERROR] Directory not found: {dataset_dir}")
        sys.exit(1)

    corrupted, zero_byte, total_valid = [], [], 0

    for root, _, files in os.walk(dataset_dir):
        for fname in files:
            if os.path.splitext(fname)[1].lower() not in VALID_EXTS:
                continue
            fpath = os.path.join(root, fname)
            if os.path.getsize(fpath) == 0:
                zero_byte.append(fpath)
                continue
            try:
                with Image.open(fpath) as img:
                    img.verify()
                total_valid += 1
            except Exception as e:
                corrupted.append((fpath, str(e)))

    print(f"Total valid images: {total_valid}")
    if total_valid == 0 or zero_byte or corrupted:
        print(f"[ERROR] Found {len(zero_byte)} 0-byte files and {len(corrupted)} corrupted images.")
        sys.exit(1)

    print("[OK] Data validation passed 100%.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/sawit_dataset")
    args = parser.parse_args()
    validate(args.data)