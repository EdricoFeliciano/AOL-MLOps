import argparse
import os
import shutil
import splitfolders

CLASS_MAP = {
    "daun sakit (899)": "daun_sakit",
    "Daun sehat (684)": "daun_sehat",
}


def prepare(raw_dir: str, clean_dir: str, output_dir: str):
    if not os.path.exists(clean_dir):
        for orig_folder, clean_name in CLASS_MAP.items():
            dest_folder = os.path.join(clean_dir, clean_name)
            os.makedirs(dest_folder, exist_ok=True)
            src_path = os.path.join(raw_dir, orig_folder)
            count = 0
            for root, _, files in os.walk(src_path):
                for f in files:
                    if f.lower().endswith((".jpg", ".jpeg", ".png")):
                        shutil.copy2(
                            os.path.join(root, f),
                            os.path.join(dest_folder, f"{clean_name}_{count}_{f}"),
                        )
                        count += 1
            print(f"{clean_name}: collected {count} images")

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    splitfolders.ratio(clean_dir, output=output_dir, seed=42, ratio=(0.7, 0.15, 0.15))
    print(f"[OK] 70/15/15 split saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=str, default="data/raw")
    parser.add_argument("--clean", type=str, default="data/clean_sawit")
    parser.add_argument("--output", type=str, default="data/sawit_dataset")
    args = parser.parse_args()
    prepare(args.raw, args.clean, args.output)