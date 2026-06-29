"""
YOLOv8 Training Script — Vision For All
Trains a Braille cell detector on your dataset.

Usage:
    python training/train.py

After training:
    Copy results/braille_yolo_v1/weights/best.pt → models/best.pt
"""
from ultralytics import YOLO

DATA_YAML   = "dataset/data.yaml"
BASE_MODEL  = "yolov8n.pt"    # yolov8s.pt for better accuracy
EPOCHS      = 50
IMAGE_SIZE  = 640
PROJECT_DIR = "results"
RUN_NAME    = "braille_yolo_v1"


def train():
    print("=" * 50)
    print("   Vision For All — YOLOv8 Training")
    print("=" * 50)
    model = YOLO(BASE_MODEL)
    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        project=PROJECT_DIR,
        name=RUN_NAME,
        patience=10,
        save=True,
        plots=True,
    )
    best_path = f"results/{RUN_NAME}/weights/best.pt"
    print(f"\n✅ Training complete!")
    print(f"   Best model: {best_path}")
    print(f"   → Copy to models/best.pt before running the app.")
    return results


if __name__ == "__main__":
    train()
