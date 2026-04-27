#!/usr/bin/env python3
import cv2
import numpy as np
from pathlib import Path
import argparse

# -- Augmentation functions --

def rotate_image(img, angle):
    (h, w) = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))


def scale_image(img, scale):
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)


def translate_image(img, tx, ty):
    (h, w) = img.shape[:2]
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (w, h))


def augmentations(img):
    """
    Generate augmented variants of the image.
    Returns a dict mapping suffix -> augmented image.
    """
    aug_dict = {}
    # rotations
    for angle in (90, 180, 270):
        aug_dict[f"rot{angle}"] = rotate_image(img, angle)
    # scalings
    for scale in (0.8, 1.2):
        aug_dict[f"scale{int(scale*100)}"] = scale_image(img, scale)
    # translations (±10% of dimension)
    h, w = img.shape[:2]
    shifts = [
        (0.1*w, 0),
        (-0.1*w, 0),
        (0, 0.1*h),
        (0, -0.1*h),
    ]
    for dx, dy in shifts:
        key = f"trans{int(dx)}_{int(dy)}"
        aug_dict[key] = translate_image(img, dx, dy)
    return aug_dict


def process_inplace(root_dir: Path):
    """
    Walk the directory tree under root_dir.
    For each image, generate augmentations in-place, saving them alongside originals.
    """
    IMG_EXTS = {".jpg", ".jpeg", ".png"}

    for img_path in root_dir.rglob("*"):
        if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # generate and save each augmented variant
        for suffix, aug_img in augmentations(img).items():
            new_name = f"{img_path.stem}_{suffix}{img_path.suffix}"
            out_path = img_path.with_name(new_name)
            cv2.imwrite(str(out_path), aug_img)
        print(f"Augmented in-place: {img_path.parent} → {len(augmentations(img))} variants")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Augment images in-place (rotate/scale/translate) while keeping original folder structure."
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Path to the root directory containing your image subfolders",
    )
    args = parser.parse_args()

    process_inplace(args.root.resolve())
