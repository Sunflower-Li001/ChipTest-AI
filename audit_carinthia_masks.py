"""核验增强数据与原图逐像素一致；沿用既有划分，不训练或重划测试集。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data/carinthia_s"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    root = DATA / "extracted/data"
    enhanced = pd.read_csv(root / "carinthia-s.csv", sep=";")
    split_path = PROJECT / "results/vision_carinthia_v1/split.csv"
    split = pd.read_csv(split_path).set_index("file_name")
    assert len(enhanced) == len(split) == 4591
    assert enhanced.filename.is_unique
    assert set(enhanced.filename + ".jpg") == set(split.index)
    entries, values, empty, modes = {}, set(), {}, {}
    grayscale_edges = 0
    identical_bytes = 0
    for row in enhanced.itertuples(index=False):
        name = row.filename + ".jpg"
        old = split.loc[name]
        assert int(old.label) == row.label
        image_path, mask_path = root / row.image_path, root / row.mask_path
        for path in [image_path, mask_path]:
            assert path.resolve().is_relative_to(root.resolve())
        original = (PROJECT / old.path).read_bytes()
        new = image_path.read_bytes()
        with Image.open(PROJECT / old.path) as a, Image.open(image_path) as b, Image.open(mask_path) as m:
            a, b = a.convert("RGB"), b.convert("RGB")
            modes[m.mode] = modes.get(m.mode, 0) + 1
            if m.mode in ("RGB", "RGBA"):
                channels = np.array(m)
                assert np.array_equal(channels[:, :, 0], channels[:, :, 1]) and np.array_equal(channels[:, :, 1], channels[:, :, 2])
                if m.mode == "RGBA":
                    assert (channels[:, :, 3] == 255).all(), name
            mask = np.array(m.convert("L"))
            assert a.size == b.size == m.size and np.array_equal(np.array(a), np.array(b)), name
            assert mask.ndim == 2 and mask.dtype == np.uint8, name
            has_gray = bool(((mask > 0) & (mask < 255)).any())
            grayscale_edges += has_gray
            values.update(int(v) for v in np.unique(mask))
            positive = int(np.count_nonzero(mask))
            if positive == 0:
                empty[str(row.label)] = empty.get(str(row.label), 0) + 1
            identical_bytes += original == new
            entries[name] = {"image_sha256": sha(original), "mask_sha256": sha(mask_path.read_bytes()),
                "mask_path": mask_path.relative_to(PROJECT).as_posix(), "label": int(row.label),
                "split": old.split, "width": m.width, "height": m.height, "nonzero_pixels": positive,
                "has_intermediate_gray": has_gray}
    output = {"source_url": "https://zenodo.org/records/16895427", "doi": "10.5281/zenodo.16895427",
        "license": "CC-BY-4.0", "attribution": "Kofler and Hasić, Carinthia-S",
        "image_count": len(entries), "new_independent_images": 0, "pixel_identical_images": len(entries),
        "byte_identical_images": identical_bytes, "observed_gray_values": sorted(values), "mask_modes": modes, "empty_masks_by_class": empty,
        "masks_with_intermediate_gray": grayscale_edges,
        "rendering": "Preserve original masks, including intermediate gray values; opacity follows gray/255. No binarization or segmentation evaluation.",
        "test_count": int((split.split == "test").sum()), "split_sha256": sha(split_path.read_bytes()),
        "archive_md5": hashlib.md5((DATA / "data.zip").read_bytes()).hexdigest(),
        "purpose": "专家二值标注只供复核对照，未训练分割模型，不作为模型预测或新增独立图像",
        "images": entries}
    (DATA / "mask_audit.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k != "images"}, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
