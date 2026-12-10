"""Prepare Label Studio review tasks, then convert submitted reviews back to YOLO."""
import argparse
import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, quote, urlsplit

import yaml
from PIL import Image

TRAIN_IMAGES = PurePosixPath("images/train")
TRAIN_LABELS = PurePosixPath("labels/train")
LOCAL_FILES_ROUTE = "/data/local-files/"


def class_names(dataset):
    names = yaml.safe_load((dataset / "data.yaml").read_text())["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    else:
        names = {int(index): name for index, name in names.items()}
    if len(names) != len(set(names.values())):
        raise ValueError("Class names must be unique in data.yaml")
    return names


def read_yolo_boxes(path):
    boxes = []
    for line in path.read_text().splitlines():
        if line.strip():
            category, cx, cy, width, height = line.split()
            boxes.append((int(category), *map(float, (cx, cy, width, height))))
    return boxes


def prepare(dataset, output, limit):
    names = class_names(dataset)
    with_unhealthy, other = [], []
    for image in sorted((dataset / TRAIN_IMAGES).glob("*.png")):
        label = dataset / TRAIN_LABELS / image.with_suffix(".txt").name
        boxes = read_yolo_boxes(label)
        group = with_unhealthy if any(names[box[0]].lower() == "unhealthy" for box in boxes) else other
        group.append((image, boxes))
    if not with_unhealthy and not other:
        raise ValueError(f"No cropped PNG files found under {dataset / TRAIN_IMAGES}")

    rng = random.Random(42)
    rng.shuffle(with_unhealthy)
    rng.shuffle(other)
    target = min(limit // 2, len(with_unhealthy))
    batch = with_unhealthy[:target] + other[:limit - target]
    batch += with_unhealthy[target:target + limit - len(batch)]
    rng.shuffle(batch)

    tasks = []
    for image, boxes in batch:
        with Image.open(image) as frame:
            image_width, image_height = frame.size
        results = []
        for index, (category, cx, cy, width, height) in enumerate(boxes, 1):
            results.append({
                "id": f"box{index}",
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": image_width,
                "original_height": image_height,
                "image_rotation": 0,
                "value": {
                    "x": round(100 * (cx - width / 2), 8),
                    "y": round(100 * (cy - height / 2), 8),
                    "width": round(100 * width, 8),
                    "height": round(100 * height, 8),
                    "rotation": 0,
                    "rectanglelabels": [names[category]],
                },
            })
        relative_image = image.relative_to(dataset).as_posix()
        tasks.append({
            "data": {"image": f"{LOCAL_FILES_ROUTE}?d={quote(relative_image)}"},
            "predictions": [{"model_version": "existing-yolo-labels", "result": results}],
        })

    view = ET.Element("View")
    ET.SubElement(view, "Image", name="image", value="$image")
    rectangles = ET.SubElement(view, "RectangleLabels", name="label", toName="image")
    for _, name in sorted(names.items()):
        ET.SubElement(rectangles, "Label", value=name)
    ET.indent(view)
    output.mkdir(parents=True, exist_ok=False)
    (output / "label_config.xml").write_text(ET.tostring(view, encoding="unicode") + "\n")
    (output / "tasks.json").write_text(json.dumps(tasks, indent=2) + "\n")
    print(f"Prepared {len(tasks)} training tasks in {output}")


def export_box(region, class_ids):
    value = region["value"]
    (name,) = value["rectanglelabels"]
    if value.get("rotation", 0) or region.get("image_rotation", 0):
        raise ValueError("Keep rectangles and images unrotated for standard YOLO boxes")
    x, y, w, h = (float(value[key]) / 100 for key in ("x", "y", "width", "height"))
    if not all(map(math.isfinite, (x, y, w, h))):
        raise ValueError("Rectangle coordinates must be finite")
    left, top = max(0, x), max(0, y)
    right, bottom = min(1, x + w), min(1, y + h)
    if right <= left or bottom <= top:
        raise ValueError("Rectangle has no area inside the image")
    return (
        f"{class_ids[name]} {(left + right) / 2:.10f} {(top + bottom) / 2:.10f} "
        f"{right - left:.10f} {bottom - top:.10f}\n"
    )


def export_yolo(dataset, exported, output):
    class_ids = {name: index for index, name in class_names(dataset).items()}
    reviewed = {}
    for task in json.loads(exported.read_text()):
        completed = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not completed:
            continue
        url = urlsplit(task["data"]["image"])
        if url.path != LOCAL_FILES_ROUTE:
            raise ValueError(f"Unexpected image URL in task {task.get('id')}")
        (relative_image,) = parse_qs(url.query)["d"]
        image = PurePosixPath(relative_image)
        if image.parent != TRAIN_IMAGES or not (dataset / image).is_file():
            raise ValueError(f"Review image does not match a training tile: {image}")
        label_name = image.with_suffix(".txt").name
        if len(completed) != 1 or label_name in reviewed:
            raise ValueError(f"Multiple submitted reviews for {image}. Keep one agreed annotation.")
        reviewed[label_name] = "".join(
            export_box(region, class_ids)
            for region in completed[0]["result"]
            if region.get("type") == "rectanglelabels" and region.get("from_name") == "label"
        )
    if not reviewed:
        raise ValueError("No submitted reviews found in the Label Studio JSON export")

    if dataset.resolve() in (output.resolve(), *output.resolve().parents):
        raise ValueError("Use a separate folder for the reviewed labels")
    output.mkdir(parents=True, exist_ok=False)
    for filename, text in reviewed.items():
        (output / filename).write_text(text)
    print(f"Saved {len(reviewed)} reviewed YOLO label files to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("dataset", type=Path)
    prepare_parser.add_argument("output", type=Path)
    prepare_parser.add_argument("--limit", type=int, default=40)
    export_parser = commands.add_parser("export-yolo")
    export_parser.add_argument("dataset", type=Path)
    export_parser.add_argument("exported", type=Path)
    export_parser.add_argument("output", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            if args.limit < 1:
                parser.error("--limit must be positive")
            prepare(args.dataset, args.output, args.limit)
        else:
            export_yolo(args.dataset, args.exported, args.output)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
