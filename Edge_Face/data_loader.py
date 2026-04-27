#!/usr/bin/env python3
import shutil
from pathlib import Path

def extract_and_cleanup(root_dir: Path):
    """
    1) For each immediate subdirectory (parent) in root_dir,
       move its subdirectories into root_dir.
    2) Remove the parent directory if it’s empty.
    """
    for parent in root_dir.iterdir():
        if not parent.is_dir():
            continue

        # Move each subfolder up into root_dir
        for sub in list(parent.iterdir()):
            if not sub.is_dir():
                continue
            dest = root_dir / sub.name
            shutil.move(str(sub), str(dest))
            print(f"Moved: {sub} → {dest}")

        # Try to delete the parent folder (will only succeed if empty)
        try:
            parent.rmdir()
            print(f"Removed empty folder: {parent}")
        except OSError:
            print(f"Skipping removal (not empty?): {parent}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract subdirectories into the root and delete their original parents if empty."
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Path to your root directory (containing 1/, 2/, …)",
    )
    args = parser.parse_args()

    extract_and_cleanup(args.root.resolve())
