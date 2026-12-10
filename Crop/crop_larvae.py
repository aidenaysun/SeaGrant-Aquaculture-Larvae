"""Crop a split YOLO detection dataset into tiles with 3–10 labeled larvae."""
import argparse
import csv
import json
import math
from pathlib import Path

import yaml
from PIL import Image, ImageOps

SPLITS = ("train", "val", "test")
MIN_LARVAE = 3
MAX_LARVAE = 10


def read_boxes(path, width, height):
    boxes = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            category, cx, cy, bw, bh = line.split()
            category = int(category)
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            if category < 0 or not all(map(math.isfinite, (cx, cy, bw, bh))):
                raise ValueError
            x1 = max(0, (cx - bw / 2) * width)
            y1 = max(0, (cy - bh / 2) * height)
            x2 = min(width, (cx + bw / 2) * width)
            y2 = min(height, (cy + bh / 2) * height)
            if x2 <= x1 or y2 <= y1:
                raise ValueError
        except ValueError:
            raise ValueError(f"Invalid YOLO detection box at {path}:{line_number}") from None
        boxes.append((category, x1, y1, x2, y2))
    return boxes


def grid_starts(length, window):
    edge = length - window
    stride = max(1, round(window * 0.8))
    return [*range(0, edge, stride), edge]


def candidate_windows(boxes, width, height, sizes):
    windows = set()
    for size in sizes:
        w, h = min(size, width), min(size, height)
        for y in grid_starts(height, h):
            for x in grid_starts(width, w):
                windows.add((x, y, x + w, y + h))
        for _, x1, y1, x2, y2 in boxes:
            # Center a crop on each larva as well as sampling the regular grid.
            x = max(0, min(width - w, round((x1 + x2 - w) / 2)))
            y = max(0, min(height - h, round((y1 + y2 - h) / 2)))
            windows.add((x, y, x + w, y + h))
    return sorted(windows)


def eligible_crops(boxes, width, height, sizes):
    for window in candidate_windows(boxes, width, height, sizes):
        left, top, right, bottom = window
        complete = set()
        labels = []
        for index, (category, x1, y1, x2, y2) in enumerate(boxes):
            a, b = max(x1, left), max(y1, top)
            c, d = min(x2, right), min(y2, bottom)
            if c <= a or d <= b:
                continue
            if len(labels) == MAX_LARVAE:
                break
            if (a, b, c, d) == (x1, y1, x2, y2):
                complete.add(index)
            w, h = right - left, bottom - top
            cx, cy = ((a + c) / 2 - left) / w, ((b + d) / 2 - top) / h
            labels.append(f"{category} {cx:.10f} {cy:.10f} {(c-a)/w:.10f} {(d-b)/h:.10f}")
        else:
            if len(complete) >= MIN_LARVAE:
                yield window, complete, labels


def choose_crops(boxes, width, height, sizes):
    candidates = list(eligible_crops(boxes, width, height, sizes))
    uncovered = set(range(len(boxes)))
    selected = []
    while candidates and uncovered:
        def score(candidate):
            _, complete, labels = candidate
            return len(complete & uncovered), len(complete) - len(labels)

        best = max(candidates, key=score)
        if not (best[1] & uncovered):
            break
        selected.append(best)
        uncovered.difference_update(best[1])
        candidates.remove(best)
    return selected, len(uncovered)


def source_pairs(root):
    manifest_path = root / "split.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    seen = set()
    for split in SPLITS:
        image_dir = root / "images" / split
        if manifest is None:
            files = sorted(path for path in image_dir.iterdir()
                           if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff",
                                                       ".bmp", ".webp"})
        else:
            files = [image_dir / name for name in manifest.get(split, ())]
        for image_path in files:
            if image_path.name.casefold() in seen:
                raise ValueError(f"Duplicate source image name in dataset: {image_path.name}")
            seen.add(image_path.name.casefold())
            label_path = root / "labels" / split / f"{image_path.stem}.txt"
            for path in (image_path, label_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
            yield split, image_path, label_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 320, 480, 640, 800, 1024])
    parser.add_argument("--dry-run", action="store_true", help="Print coverage without saving tiles")
    args = parser.parse_args()
    if min(args.sizes) <= 0:
        parser.error("Crop sizes must be positive")
    root, output = args.source.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        parser.error("Use a separate output folder outside the source dataset")

    config = yaml.safe_load((root / "data.yaml").read_text())
    names = config["names"]
    pairs = list(source_pairs(root))
    if not pairs:
        parser.error("No source images found")
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=False)
        for split in SPLITS:
            (output / "images" / split).mkdir(parents=True)
            (output / "labels" / split).mkdir(parents=True)

    tile_rows, source_rows = [], []
    for split, image_path, label_path in pairs:
        with Image.open(image_path) as source_image:
            image = ImageOps.exif_transpose(source_image)
            width, height = image.size
            boxes = read_boxes(label_path, width, height)
            selected, uncovered = choose_crops(boxes, width, height, args.sizes)
            source_rows.append((split, image_path.name, len(boxes), len(selected), uncovered))
            for (left, top, right, bottom), complete, labels in selected:
                w, h = right - left, bottom - top
                stem = f"{image_path.stem}_x{left}_y{top}_{w}x{h}"
                tile_rows.append((split, image_path.name, stem + ".png", left, top, w, h,
                                  len(labels), len(complete)))
                if not args.dry_run:
                    tile = image.crop((left, top, right, bottom))
                    if tile.mode in {"CMYK", "YCbCr", "LAB", "HSV"}:
                        tile = tile.convert("RGB")
                    tile.save(output / "images" / split / (stem + ".png"))
                    (output / "labels" / split / (stem + ".txt")).write_text(
                        "\n".join(labels) + "\n"
                    )

    for split in SPLITS:
        rows = [row for row in source_rows if row[0] == split]
        total_boxes = sum(row[2] for row in rows)
        uncovered = sum(row[4] for row in rows)
        print(f"{split}: {len(rows)} fields, {sum(row[3] for row in rows)} tiles, "
              f"{total_boxes - uncovered}/{total_boxes} boxes fully covered")
        if rows and not any(row[3] for row in rows):
            print(f"  No qualifying {split} crops. Try more sizes or review the source labels.")
    if args.dry_run:
        return

    for filename, header, rows in (
        ("tiles.csv", ("split", "source_image", "tile", "x", "y", "width", "height",
                       "label_count", "complete_boxes"), tile_rows),
        ("coverage.csv", ("split", "source_image", "source_boxes", "tiles",
                          "boxes_without_complete_crop"), source_rows),
    ):
        with (output / filename).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)

    tiled_config = {"path": str(output), "names": names}
    for split in SPLITS:
        if any(row[0] == split for row in tile_rows) or split in {"train", "val"}:
            tiled_config[split] = f"images/{split}"
    (output / "data.yaml").write_text(yaml.safe_dump(tiled_config, sort_keys=False))


if __name__ == "__main__":
    main()
