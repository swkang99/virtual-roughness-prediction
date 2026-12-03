"""
DTD(Describable Textures Dataset) classification dataset for backbone pretraining.

Mirrors src/data/dataset.py's PatchDataset interface -- (texture, height, normal, label) --
so the existing TransformerRegressor backbone (LSFG + local/global transformer + CNN,
see src/model/prediction/proposed/transformer/transformer_model_H.py) can consume DTD
samples without any change to its forward()/build_input_maps() code path.

DTD has no height or normal map (it's a plain RGB photo dataset), so those two channels
are filled with the SAME "no geometry" constant tensors the project already uses for its
--inputs texture input-ablation variant (see INPUT_VARIANTS / InputAblation in
test/cv/cv_experiment.py): flat height = 0.5, straight-up normal = (0.5, 0.5, 1.0) in the
[0,1] range that transforms.ToTensor() produces (RGB 128,128,255 if you ever want to look
at it as an image). Generated on-the-fly per __getitem__, not written to disk, for the
same reason InputAblation does it that way -- it's just a placeholder with zero information
content, so there is nothing to cache.

Expected on-disk layout (official DTD release, dtd-r1.0.1.tar.gz):
    <data_root>/
        images/<category>/<category>_####.jpg      (47 categories, ~120 images each)
        labels/train{1..10}.txt                     (relative paths, one per line)
        labels/val{1..10}.txt
        labels/test{1..10}.txt

Each line in labels/*.txt is a path relative to images/, e.g. "banded/banded_0002.jpg".
We use split index 1 (train1/val1/test1) by default -- DTD ships 10 predefined splits for
cross-validating the *classification* task itself, which is irrelevant to us (we only care
about this being a reasonable, non-overfit train/val split for pretraining); any single
split is fine, and this is NOT the same CV used for the roughness model elsewhere in this
project (no connection to Tier A/A'/B or StratifiedGroupKFold -- plain image classification
on an unrelated dataset).
"""
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Fixed by the DTD release -- do not infer from disk, so a partially-downloaded or
# re-sorted folder still gives the same label ids on every machine / every run.
DTD_CLASSES = [
    "banded", "blotchy", "braided", "bubbly", "bumpy", "chequered", "cobwebbed",
    "cracked", "crosshatched", "crystalline", "dotted", "fibrous", "flecked",
    "freckled", "frilly", "gauzy", "grid", "grooved", "honeycombed", "interlaced",
    "knitted", "lacelike", "lined", "marbled", "matted", "meshed", "paisley",
    "perforated", "pitted", "pleated", "polka-dotted", "porous", "potholed",
    "scaly", "smeared", "spiralled", "sprinkled", "stained", "stratified",
    "striped", "studded", "swirly", "veined", "waffled", "woven", "wrinkled",
    "zigzagged",
]
assert len(DTD_CLASSES) == 47, f"expected 47 DTD classes, got {len(DTD_CLASSES)}"
CLASS_TO_IDX = {name: i for i, name in enumerate(DTD_CLASSES)}


def _read_split_file(path):
    """labels/{train,val,test}<k>.txt -> list of relative image paths (str)."""
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def build_dtd_split_df(data_root, split, split_idx=1):
    """
    Build a (path, label_idx, label_name) list for one of DTD's predefined splits.

    data_root: path to the extracted DTD folder (contains images/ and labels/)
    split:     'train' | 'val' | 'test'
    split_idx: 1-10 (DTD ships 10 predefined splits; see module docstring -- any one is fine)

    Returns a list of dicts: {"texture_path": ..., "label": int, "class_name": str}
    """
    data_root = Path(data_root)
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be 'train'/'val'/'test', got {split!r}")

    split_file = data_root / "labels" / f"{split}{split_idx}.txt"
    if not split_file.exists():
        raise FileNotFoundError(
            f"DTD split file not found: {split_file}\n"
            f"Expected the official DTD layout (<data_root>/images/..., <data_root>/labels/...). "
            f"If your extracted folder looks different, point --data_root at the directory that "
            f"directly contains 'images/' and 'labels/'."
        )

    rel_paths = _read_split_file(split_file)
    rows = []
    for rel in rel_paths:
        class_name = rel.split("/")[0]
        if class_name not in CLASS_TO_IDX:
            raise ValueError(
                f"Unrecognized DTD class folder '{class_name}' from line '{rel}' in {split_file}. "
                f"This DTD_CLASSES list may be out of date with the data on disk -- check the "
                f"actual folder names under {data_root / 'images'}."
            )
        img_path = data_root / "images" / rel
        rows.append({
            "texture_path": str(img_path),
            "label": CLASS_TO_IDX[class_name],
            "class_name": class_name,
        })

    missing = [r["texture_path"] for r in rows if not Path(r["texture_path"]).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)}/{len(rows)} images listed in {split_file} are missing on disk "
            f"(first missing: {missing[0]}). Check that the DTD archive extracted cleanly."
        )

    return rows


class DTDDataset(Dataset):
    """
    Returns (texture, height, normal, label) just like PatchDataset, so it is a drop-in
    replacement wherever a (texture, height, normal, y) 4-tuple dataset is expected
    (train_torch / train_full's batch unpacking, TierWeighted wrapping, etc.) --
    except label is a classification class index (long), not a roughness float.

    image_size: must match the model's expected input (256, the project default -- see
    TransformerRegressor(image_size=256) / window_partitioning in transformer_model_H.py).
    """

    def __init__(self, rows, image_size=256):
        self.rows = rows
        self.image_size = image_size
        # Resize (not crop) to the model's expected square input. DTD images are not
        # all square and not all >=256px, so a center-crop could fail on smaller images;
        # resize keeps every sample usable and matches what "Texture only" ablation runs
        # on real data effectively assume (full-frame content, no occlusion).
        self.to_tensor = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        texture_image = Image.open(row["texture_path"]).convert("L")
        texture_image = self.to_tensor(texture_image)  # [1, H, W], float in [0, 1]

        # "No geometry" placeholders -- identical convention to InputAblation in
        # test/cv/cv_experiment.py (flat height 0.5, straight-up normal (0.5, 0.5, 1.0)).
        height_map = torch.full((1, self.image_size, self.image_size), 0.5, dtype=torch.float32)
        normal_map = torch.empty((3, self.image_size, self.image_size), dtype=torch.float32)
        normal_map[0] = 0.5
        normal_map[1] = 0.5
        normal_map[2] = 1.0

        label = torch.tensor(row["label"], dtype=torch.long)

        return texture_image, height_map, normal_map, label

    def write_manifest_csv(self, path):
        """Optional convenience: dump the resolved (path, label) list for inspection /
        reproducibility logging. Not required for training."""
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["texture_path", "label", "class_name"])
            w.writeheader()
            for r in self.rows:
                w.writerow(r)
