Data Lableing
# SeaGrant Aquaculture Larvae
Project Description + Outline

# Data Labeling

Generate draft bounding boxes with RF-DETR Small, review them locally in Labelme, and upload the corrected annotations to the original images in an existing Roboflow annotation job. Each larva gets one rectangular box labeled `healthy` or `unhealthy`. Model inference and editing happen locally and use no Roboflow Label Assist credits.

## Setup

You need Git, Git LFS, uv, and a desktop session that can open Labelme. The commands below use Bash on Linux or Ubuntu in WSL. The project requires Python 3.12 or newer.

Run these commands from the repository root:

```bash
uv sync --locked
git lfs install
git lfs pull --include="weights/weights.pt"
```

Use the project’s fine-tuned RF-DETR Small checkpoint at `weights/weights.pt`. If Git LFS has not downloaded the checkpoint, the file will contain only a short pointer and the model will fail to load.

## 1. Generate draft annotations

Put local copies of the images from your assigned Roboflow job into `annotated_images/`. Keep their filenames and original geometry. Resizing, cropping, or rotating an exported image can make its boxes land in the wrong places when uploaded to the original.

Open `generate_boxes.py` and make sure the model is initialized with the `pretrain_weights` argument. If your copy uses `preannotated_images_weights`, replace that line with:

```python
model = RFDETRSmall(pretrain_weights="./weights/weights.pt")
```

The script currently maps class ID `1` to `healthy` and ID `2` to `unhealthy`. If you switch checkpoints, verify the new checkpoint’s class IDs before generating annotations.

```bash
uv run python generate_boxes.py
```

This writes a Labelme `.json` beside each image. Existing JSONs are skipped. To compare a new model on images you already labeled, run it in a separate folder or move the JSONs for those specific images aside first.

## 2. Review in Labelme

```bash
uvx labelme annotated_images --labels healthy,unhealthy
```

Open an image from the file list. Labelme loads the matching JSON beside it. Check every larva, including faint larvae near the frame edges and larvae that touch. Remove duplicate boxes and boxes on debris, add missed larvae, and correct the status using your team’s labeling criteria.

| Action | Control |
| --- | --- |
| Add a box | Right-click → **Create Rectangle** |
| Move or resize a box | `Ctrl+J`, then select and adjust the box |
| Change a label | Select the box, then press `Ctrl+E` |
| Delete a box | Select it, then press `Delete` |
| Save | `Ctrl+S` |
| Next or previous image | `D` or `A` |

Save every reviewed image. The uploader expects one Labelme JSON for each image in the assigned job.

## 3. Upload to the existing Roboflow job

Use a Roboflow API key with permission to write annotations. Set it in your terminal. Keep the key out of the repository.

```bash
read -rsp 'Roboflow API key: ' ROBOFLOW_API_KEY
echo
export ROBOFLOW_API_KEY

rf_args=(--workspace YOUR_WORKSPACE --project YOUR_PROJECT)
uv run python upload_labelme_to_roboflow.py "${rf_args[@]}"
```

Use the workspace and project slugs from the Roboflow project URL. Running the uploader without `--job` lists the available jobs. Find your assignment in the output and add its ID:

```bash
rf_args+=(--job YOUR_JOB_ID)
uv run python upload_labelme_to_roboflow.py "${rf_args[@]}"
```

This is a dry run. It matches local filenames to the existing Roboflow image IDs and validates the boxes. The default folder is `annotated_images/`, and the default job size is 100. Add `--folder PATH` for a different local folder or `--expected N` for an assignment of a different size.

Upload one image first:

```bash
uv run python upload_labelme_to_roboflow.py "${rf_args[@]}" --upload --limit 1
```

In Roboflow, open **Annotate → your assigned job → Annotated**. Find the image printed by the script and verify that the boxes line up and both class names are correct. Once the first image is verified, upload the rest:

```bash
uv run python upload_labelme_to_roboflow.py "${rf_args[@]}" --upload --offset 1
```

The script converts Labelme rectangles to Pascal VOC XML and attaches the annotations to the existing image IDs. It skips images that Roboflow reports as already annotated. Compare any skipped images against your reviewed local copies if you expected changes. The upload leaves images in the annotation job for the project’s normal review or Dataset approval step.

## Common issues

| Symptom | What to check |
| --- | --- |
| A photo has no boxes in Labelme | Check that its image and same-stem JSON are in the same folder. |
| The generator reports an unexpected class ID | Verify the class mapping for the exact checkpoint you loaded. |
| The uploader reports missing or ambiguous matches | Check that you selected the right job and kept the filenames from your download. |
| The job count updated but the Dataset count did not | The uploader saves to the annotation job. Dataset membership changes when the images are added through the project’s review workflow. |
