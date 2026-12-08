"""Attach reviewed Labelme rectangles to the existing images in a Roboflow job."""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

CLASSES = {"healthy", "unhealthy"}


def job_image_ids(project, job_id, expected):
    # The assignment has 100 images, which fits in one page (maximum 200).
    page = project.get_annotation_job_images(job_id, limit=200)
    items = page.get("imageIds", page.get("images", page.get("image_ids")))
    if not isinstance(items, list):
        raise ValueError(f"Unexpected job response fields: {list(page)}")
    ids = [item["id"] if isinstance(item, dict) else item for item in items]
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(f"Expected {expected} unique job image IDs, got {len(ids)}")
    return ids


def match_images(folder, remote_images):
    by_name = defaultdict(set)
    for image_id, info in remote_images.items():
        name = Path(info["name"]).name
        path = Path(name)
        for alias in (name, path.stem + "_" + path.suffix.lstrip(".")):
            by_name[alias.casefold()].add(image_id)

    matched = {}
    for file in sorted(folder.glob("*.json")):
        if file.name == "_annotations.coco.json":
          continue
        data = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "imagePath" not in data:
            raise ValueError(f"{file.resolve()}: missing Labelme imagePath")
        name = Path(data["imagePath"]).name
        if not (folder / name).is_file():
            raise ValueError(f"{file.name}: missing local image {name}")

        prefix, marker, suffix = name.partition(".rf.")
        candidates = by_name[name.casefold()] | by_name[prefix.casefold()]
        hint = Path(suffix).stem
        if marker and hint in candidates:
            candidates = {hint}
        if len(candidates) != 1:
            raise ValueError(f"{name}: expected one match in the job, got {sorted(candidates)}")
        image_id = next(iter(candidates))
        if image_id in matched:
            raise ValueError(f"{name}: multiple local labels match job image {image_id}")
        matched[image_id] = (name, data)

    missing = remote_images.keys() - matched.keys()
    if missing:
        raise ValueError(f"Missing local labels for {len(missing)} job images")
    return matched


def make_voc(data, original_name):
    width, height = int(data["imageWidth"]), int(data["imageHeight"])
    if width <= 0 or height <= 0:
        raise ValueError(f"{original_name}: invalid image dimensions")
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = original_name
    size = ET.SubElement(root, "size")
    for field, value in (("width", width), ("height", height), ("depth", 3)):
        ET.SubElement(size, field).text = str(value)

    for shape in data["shapes"]:
        if shape["shape_type"] != "rectangle" or shape["label"] not in CLASSES:
            raise ValueError(f"{original_name}: unexpected shape or label: {shape}")
        (x1, y1), (x2, y2) = shape["points"]
        xmin = max(0, math.floor(min(x1, x2)))
        ymin = max(0, math.floor(min(y1, y2)))
        xmax = min(width, math.ceil(max(x1, x2)))
        ymax = min(height, math.ceil(max(y1, y2)))
        if xmin >= xmax or ymin >= ymax:
            raise ValueError(f"{original_name}: empty bounding box: {shape['points']}")
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = shape["label"]
        box = ET.SubElement(obj, "bndbox")
        for field, value in zip(("xmin", "ymin", "xmax", "ymax"), (xmin, ymin, xmax, ymax)):
            ET.SubElement(box, field).text = str(value)
    return ET.ElementTree(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--job", help="Existing annotation job ID")
    parser.add_argument("--folder", type=Path, default=Path("annotated_images"))
    parser.add_argument("--expected", type=int, default=100)
    parser.add_argument("--upload", action="store_true", help="Write annotations to Roboflow")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many sorted images")
    parser.add_argument("--limit", type=int, help="Process at most this many images")
    args = parser.parse_args()
    if not 1 <= args.expected <= 200 or args.offset < 0 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("Expected count must be 1–200, offset nonnegative, and limit positive")
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        parser.error("Set ROBOFLOW_API_KEY in your shell")

    from roboflow import Roboflow

    project = Roboflow(api_key=key).workspace(args.workspace).project(args.project)
    if not args.job:
        for job in project.get_annotation_jobs()["jobs"]:
            print(job["id"], job["name"], job["numImages"])
        return

    remote = {image_id: project.image(image_id) for image_id in job_image_ids(
        project, args.job, args.expected
    )}
    matched = match_images(args.folder, remote)
    prepared = []
    for image_id, (name, data) in matched.items():
        info = remote[image_id]
        original = Path(info["name"]).name
        for key, field in (("width", "imageWidth"), ("height", "imageHeight")):
            if info.get(key) is not None and int(info[key]) != int(data[field]):
                raise ValueError(f"{name}: {key} differs from the original; check preprocessing")
        prepared.append((name, image_id, original, make_voc(data, original)))

    stop = None if args.limit is None else args.offset + args.limit
    print(f"Validated {len(prepared)} matches. {'Uploading' if args.upload else 'Dry run'}.")
    with TemporaryDirectory() as temp_dir:
        for index, (name, image_id, original, xml) in enumerate(
            prepared[args.offset:stop], start=args.offset
        ):
            if args.upload:
                path = Path(temp_dir) / Path(original).with_suffix(".xml")
                xml.write(path, encoding="utf-8", xml_declaration=True)
                response, _, _ = project.save_annotation(
                    image_id=image_id,
                    annotation_path=str(path),
                    is_prediction=False,
                    annotation_overwrite=False,
                    add_to_dataset=False,
                )
                if response.get("warn") == "already annotated":
                    print(f"Skipped {original} ({image_id}): already annotated", flush=True)
                    continue
                if not response.get("success"):
                    raise RuntimeError(f"Roboflow did not confirm upload for {name}: {response}")
            print(f"{index + 1:3}  {name} -> {original} ({image_id})", flush=True)


if __name__ == "__main__":
    main()
