"""
Google Colab Training Script for Custom Helmet + Triple-Riding YOLO11 Model.
Run this in Google Colab (with T4 GPU enabled) using any YOLO-format dataset
containing classes like: motorcycle, rider, helmet, no-helmet.

Steps:
1. Upload your dataset zip (with data.yaml) to Colab or download via Roboflow API.
2. !pip install ultralytics albumentations
3. Run this script -> download runs/detect/helmet_triple_yolo11/weights/best.pt
4. Place best.pt inside capstone-backend/weights/best.pt -> restart run_backend.bat!
"""

from ultralytics import YOLO


def train_custom_model(data_yaml: str = "dataset/data.yaml", epochs: int = 30) -> None:
    """Fine-tune YOLO11s on custom Indian traffic helmet & rider annotations."""
    model = YOLO("yolo11s.pt")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=16,
        patience=10,
        name="helmet_triple_yolo11",
        hsv_v=0.4,       # brightness variation for night/day robustness
        degrees=5.0,
        fliplr=0.5,
    )
    print("Training complete! Best weights saved at:", results.save_dir / "weights" / "best.pt")

    metrics = model.val(split="test")
    print(f"mAP@0.50: {metrics.box.map50:.4f} | mAP@0.50:0.95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    train_custom_model()
