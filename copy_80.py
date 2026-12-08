from pathlib import Path
from shutil import copy2

source = Path("train")
reviewed = set(Path("reviewed_20.txt").read_text(encoding="utf-8-sig").splitlines())
images = {
    p.name for p in source.iterdir()
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
}
if len(images) != 100 or len(reviewed) != 20 or not reviewed <= images:
    raise SystemExit("Expected 100 images and 20 exact reviewed filenames.")

remaining = sorted(images - reviewed)
stage = Path("remaining_80")
stage.mkdir()
for name in remaining:
    copy2(source / name, stage / name)

Path("remaining_80.txt").write_text("\n".join(remaining) + "\n", encoding="utf-8")
print(f"Copied {len(remaining)} images into {stage}")
