from pathlib import Path

from ultralytics import YOLO


def main():
    inference_dir = Path(__file__).resolve().parent
    project_dir = inference_dir.parent
    model = YOLO(inference_dir / "weights" / "larvae-best.pt")
    model.predict(
        source=project_dir / "larvae-yolo-90" / "images" / "val",
        device="cpu",
        imgsz=1280,
        conf=0.50,
        save=True,
        project=str(project_dir / "runs" / "larvae-review"),
        name="val-conf050",
    )


if __name__ == "__main__":
    main()
