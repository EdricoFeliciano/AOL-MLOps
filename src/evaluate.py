import argparse
import json
from ultralytics import YOLO


def evaluate(model_path: str, data_dir: str, output_file: str):
    model = YOLO(model_path)
    metrics = model.val(data=data_dir, split="test")

    results = {
        "top1_accuracy": round(float(metrics.top1), 4),
        "top5_accuracy": round(float(metrics.top5), 4),
    }

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[OK] Test evaluation complete: {results}")
    print(f"[OK] Saved metrics to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/best.pt")
    parser.add_argument("--data", type=str, default="data/sawit_dataset")
    parser.add_argument("--output", type=str, default="metrics.json")
    args = parser.parse_args()
    evaluate(args.model, args.data, args.output)