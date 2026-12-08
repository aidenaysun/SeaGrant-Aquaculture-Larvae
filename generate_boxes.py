import json
from pathlib import Path

from PIL import Image, ImageOps
from rfdetr import RFDETRSmall

model = RFDETRSmall(preannotated_images_weights="weights/weights.pt")
classes = {"healthy", "unhealthy"}
class_by_id = {1: "healthy", 2: "unhealthy"}

images = sorted(
    path for path in Path("annotated_images").iterdir()
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

for path in images:
    output = path.with_suffix(".json")
    if output.exists():
        continue

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    detections = model.predict(image, threshold=0.25)
    shapes = []
    for box, raw_id in zip(detections.xyxy, detections.class_id):
        class_id = int(raw_id)
        if class_id not in class_by_id:
            raise ValueError(f"{path.name}: unexpected model class ID {class_id}")

        shapes.append({
            "label": class_by_id[class_id],
            "points": box.reshape(2, 2).tolist(),
            "group_id": None,
            "shape_type": "rectangle",
            "flags": {},
        })
    output.write_text(json.dumps({
        "flags": {},
        "shapes": shapes,
        "imagePath": path.name,
        "imageData": None,
        "imageHeight": image.height,
        "imageWidth": image.width,
    }, indent=2), encoding="utf-8")
    print(f"{path.name}: {len(shapes)} suggested boxes")