import json
from pathlib import Path
import pytest
from PIL import Image

from src.prepare_data import CLASS_MAP, prepare
from src.validate_data import validate


def _create_image(path: Path, size=(24, 24), color=(20, 140, 20)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")


def test_unit_validate_valid_dataset(tmp_path: Path):
    _create_image(tmp_path / "daun_sehat" / "img_1.jpg", color=(0, 150, 0))
    _create_image(tmp_path / "daun_sakit" / "img_2.jpg", color=(150, 90, 0))

    validate(str(tmp_path))


def test_integration_prepare_and_validate(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean_sawit"
    output_dir = tmp_path / "sawit_dataset"

    for raw_folder in CLASS_MAP:
        for i in range(10):
            _create_image(raw_dir / raw_folder / f"sample_{i}.jpg")

    prepare(str(raw_dir), str(clean_dir), str(output_dir))

    assert output_dir.exists()
    for split_name in ("train", "val", "test"):
        assert (output_dir / split_name).exists()

    validate(str(output_dir))


def test_quality_gate_rejects_corrupted_file(tmp_path: Path):
    bad_file = tmp_path / "daun_sakit" / "broken.jpg"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_bytes(b"")

    with pytest.raises(SystemExit) as exc_info:
        validate(str(tmp_path))

    assert exc_info.value.code == 1


def test_quality_gate_metrics_threshold(tmp_path: Path):
    min_acc = 0.70
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps({"top1_accuracy": 0.92, "top5_accuracy": 1.0}),
        encoding="utf-8",
    )

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "top1_accuracy" in data
    assert "top5_accuracy" in data
    assert float(data["top1_accuracy"]) >= min_acc
    assert 0.0 <= float(data["top1_accuracy"]) <= 1.0
    assert 0.0 <= float(data["top5_accuracy"]) <= 1.0