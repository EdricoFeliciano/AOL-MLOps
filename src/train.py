import argparse
import os
import shutil
import wandb
from ultralytics import YOLO


def train(data_dir: str, epochs: int, imgsz: int, batch: int, lr0: float, project_name: str):
    run = wandb.init(
        project=project_name,
        config={
            "model": "yolov8n-cls.pt",
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "lr0": lr0,
        },
    )

    model = YOLO("yolov8n-cls.pt")
    results = model.train(
        data=data_dir,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        cache=False,
        project="runs/classify",
        name=run.name,
        exist_ok=True,
    )

    best_weights = os.path.join(results.save_dir, "weights", "best.pt")
    os.makedirs("models", exist_ok=True)
    target_path = os.path.join("models", "best.pt")
    shutil.copy2(best_weights, target_path)

    artifact = wandb.Artifact("sawit-yolov8-cls", type="model")
    artifact.add_file(target_path)
    run.log_artifact(artifact)
    run.finish()

    print(f"[OK] Training complete. Best model saved to: {target_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/sawit_dataset")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--project", type=str, default="sawit-mlops")
    args = parser.parse_args()
    train(args.data, args.epochs, args.imgsz, args.batch, args.lr0, args.project)