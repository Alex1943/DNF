"""Single-frame packed RAW dataset adapter for DatasetGen manifests."""
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from utils.registry import DATASET_REGISTRY


def _resolve(root, path):
    if not path:
        return None
    return path if os.path.isabs(path) else os.path.join(root, path.replace("\\", os.sep))


@DATASET_REGISTRY.register()
class DatasetGenRAWSet(Dataset):
    """Read one 4-plane LQ and linear-HDR GT pair per manifest row."""

    def __init__(self, data_path, manifest="manifest.csv", split="train",
                 patch_size=None, subsets="all", max_samples=None, **kwargs):
        self.root = os.path.abspath(os.path.expanduser(data_path))
        manifest_path = _resolve(self.root, manifest)
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError("DatasetGen manifest not found: %s" % manifest_path)
        if split not in ("train", "test", "valid"):
            raise ValueError("Unsupported split: %s" % split)
        self.split = "train" if split == "valid" else split
        self.patch_size = int(patch_size) if patch_size else None
        if isinstance(subsets, str):
            self.subsets = None if subsets.lower() == "all" else {
                item.strip() for item in subsets.split(",") if item.strip()}
        else:
            self.subsets = None if not subsets else set(subsets)
        with open(manifest_path, "r", encoding="utf-8-sig", newline="") as handle:
            rows = (list(csv.DictReader(handle)) if manifest_path.lower().endswith(".csv")
                    else [json.loads(line) for line in handle if line.strip()])
        self.rows = []
        for row in rows:
            paths = row.get("paths", {}) if isinstance(row.get("paths"), dict) else {}
            row["input_path"] = row.get("input_path") or paths.get("input")
            row["gt_path"] = row.get("gt_path") or paths.get("gt")
            if row.get("split") != self.split:
                continue
            if self.subsets and row.get("subset") not in self.subsets:
                continue
            if not row.get("input_path") or not row.get("gt_path"):
                raise ValueError("Manifest row is missing input/GT path: %r" % row)
            row["input_path"] = _resolve(self.root, row["input_path"])
            row["gt_path"] = _resolve(self.root, row["gt_path"])
            # DatasetGen's CSV metadata_path points to degradation_metadata.json;
            # only raw_metadata_path may identify camera/ISP metadata.
            row["metadata_path"] = _resolve(self.root, row.get("raw_metadata_path"))
            if row["metadata_path"] is None:
                row["metadata_path"] = os.path.join(os.path.dirname(row["gt_path"]), "metadata.npy")
            self.rows.append(row)
        if max_samples:
            self.rows = self.rows[:int(max_samples)]
        if not self.rows:
            raise ValueError("No DatasetGen samples selected for split=%s" % self.split)
        self.subset_counts = {}
        for row in self.rows:
            subset = row.get("subset", "unknown")
            self.subset_counts[subset] = self.subset_counts.get(subset, 0) + 1
        print("DatasetGen RAW %s: %d samples (%s)" %
              (self.split, len(self.rows), self.subset_counts))

    @staticmethod
    def _load_raw(path, is_input):
        if not os.path.isfile(path):
            raise FileNotFoundError("DatasetGen RAW file missing: %s" % path)
        array = np.load(path, allow_pickle=False)
        if array.ndim != 3:
            raise ValueError("Expected HWC/CHW packed RAW, got %s: %s" % (array.shape, path))
        if array.shape[-1] == 4:
            array = array.transpose(2, 0, 1)
        elif array.shape[0] != 4:
            raise ValueError("Packed RAW must have four planes: %s" % path)
        if not np.isfinite(array).all():
            raise ValueError("RAW contains NaN/Inf: %s" % path)
        array = np.ascontiguousarray(array, dtype=np.float32)
        return torch.from_numpy(array) / 1023.0 if is_input else torch.from_numpy(array)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        lq = self._load_raw(row["input_path"], True)
        gt = self._load_raw(row["gt_path"], False)
        if lq.shape != gt.shape:
            raise ValueError("RAW pair shape mismatch for %s: %s vs %s" %
                             (row.get("sample_id", index), tuple(lq.shape), tuple(gt.shape)))
        if not os.path.isfile(row["metadata_path"]):
            raise FileNotFoundError("RAW ISP metadata missing: %s" % row["metadata_path"])
        metadata = np.load(row["metadata_path"], allow_pickle=True).item()
        for key in ("red_gain", "blue_gain", "cam2rgb"):
            if key not in metadata:
                raise KeyError("RAW metadata lacks %s: %s" % (key, row["metadata_path"]))
        meta = {key: torch.as_tensor(np.asarray(value, dtype=np.float32))
                for key, value in metadata.items()}
        if self.split == "train" and self.patch_size:
            size = self.patch_size
            pad_h, pad_w = max(0, size - lq.shape[-2]), max(0, size - lq.shape[-1])
            if pad_h or pad_w:
                lq = F.pad(lq, (0, pad_w, 0, pad_h), mode="reflect")
                gt = F.pad(gt, (0, pad_w, 0, pad_h), mode="reflect")
            top = int(torch.randint(0, lq.shape[-2] - size + 1, (1,)).item())
            left = int(torch.randint(0, lq.shape[-1] - size + 1, (1,)).item())
            lq = lq[:, top:top + size, left:left + size]
            gt = gt[:, top:top + size, left:left + size]
        return {"noisy_raw": lq.contiguous(), "clean_raw": gt.contiguous(),
                "meta": meta, "img_file": row.get("sample_id") or os.path.basename(row["input_path"]),
                "subset": row.get("subset", "unknown")}
