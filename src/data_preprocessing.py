"""Stages 1-3: dataset validation, image preprocessing and leakage-safe splitting.

Run from the project root:
    python src/data_preprocessing.py --zip path/to/dataset.zip
This file does not need TensorFlow.
"""
import argparse
import hashlib
import random
import shutil
import zipfile
from pathlib import Path

import cv2
import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------- Shared settings (every other file imports these) ----------------
ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_DIR = ROOT / "dataset" / "original_dataset"
SPLIT_DIR = ROOT / "dataset" / "split_dataset"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

IMG_SIZE = 224
SEED = 42
CLASS_NAMES = ["NotSmoking", "Smoking"]          # index 0 and index 1
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
EXPECTED_PER_CLASS = 1200                        # stated on the Mendeley page
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
NEAR_DUPLICATE_DISTANCE = 6                      # max differing bits out of 64

SMOKING_FOLDERS = {"smoking", "smoker", "smokers"}
NOT_SMOKING_FOLDERS = {"notsmoking", "nonsmoking", "nosmoking", "notsmoker",
                       "nonsmoker", "nonsmokers", "notsmokers"}


# ---------------- Image loading ----------------
def decode_image(data: bytes) -> np.ndarray:
    """Turn raw file bytes into an RGB image. Raises ValueError if unreadable."""
    if not data:
        raise ValueError("The file is empty.")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The file is not a readable image (corrupted or unsupported).")
    # OpenCV loads channels as BGR; TensorFlow and Matplotlib expect RGB.
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_rgb(path) -> np.ndarray:
    return decode_image(Path(path).read_bytes())


def resize_image(rgb: np.ndarray) -> np.ndarray:
    """Every image must have the same shape. INTER_AREA is good for shrinking."""
    return cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def normalize(images: np.ndarray) -> np.ndarray:
    """Scale pixels from 0-255 to 0-1 so that training is numerically stable."""
    return images.astype("float32") / 255.0


# ---------------- Stage 1: find, label and validate ----------------
def extract_zip(zip_path, target=ORIGINAL_DIR):
    """Extract the downloaded archive, including any ZIP files stored inside it."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target)
    done = set()
    while True:
        inner = [z for z in target.rglob("*.zip") if z not in done]
        if not inner:
            break
        for z in inner:
            done.add(z)
            with zipfile.ZipFile(z) as archive:
                archive.extractall(z.with_suffix(""))
    print(f"Extracted to {target}")


def _clean(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def infer_label(path: Path, root: Path):
    """Read the label from a class folder name or a file name prefix."""
    folder_label = None
    for folder in reversed(path.relative_to(root).parts[:-1]):   # nearest folder first
        name = _clean(folder)
        if name in NOT_SMOKING_FOLDERS:
            folder_label = "NotSmoking"
            break
        if name in SMOKING_FOLDERS:
            folder_label = "Smoking"
            break

    stem, file_label = _clean(path.stem), None
    if stem.startswith(("notsmok", "nonsmok", "nosmok")):
        file_label = "NotSmoking"
    elif stem.startswith("smok"):
        file_label = "Smoking"

    if folder_label and file_label and folder_label != file_label:
        raise ValueError(f"Folder and file name disagree about the label: {path}")
    return folder_label or file_label


def perceptual_hash(rgb: np.ndarray) -> int:
    """pHash: a 64-bit fingerprint that changes little after resizing/recompression."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def scan_dataset(source=ORIGINAL_DIR) -> pd.DataFrame:
    """Check every image and return one table row per file."""
    source = Path(source)
    rows, unlabeled = [], []
    for path in sorted(source.rglob("*")):
        if (not path.is_file() or path.suffix.lower() not in EXTENSIONS
                or "__MACOSX" in path.parts or path.name.startswith("._")):
            continue
        label = infer_label(path, source)
        if label is None:
            unlabeled.append(path)
            continue
        row = {"path": str(path), "label": label, "valid": False,
               "sha": None, "phash": None, "flip_phash": None, "error": ""}
        try:
            rgb = read_rgb(path)
            # Hash decoded pixels (plus shape) to find identical pictures.
            row["sha"] = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
            row["phash"] = perceptual_hash(rgb)
            row["flip_phash"] = perceptual_hash(rgb[:, ::-1].copy())   # mirrored copies
            row["valid"] = True
        except (ValueError, OSError, cv2.error) as exc:
            row["error"] = str(exc)
        rows.append(row)

    if unlabeled:
        examples = "\n  ".join(str(p) for p in unlabeled[:10])
        raise ValueError(
            f"{len(unlabeled)} images have no recognisable label. Put them in folders "
            f"named Smoking and NotSmoking. Examples:\n  {examples}")
    if not rows:
        raise FileNotFoundError(f"No images found in {source}. Download the dataset first.")
    return pd.DataFrame(rows)


def group_duplicates(df: pd.DataFrame):
    """Remove exact copies and give near-duplicates the same group number.

    Returns (clean_table, report). A whole group is later placed in ONE split.
    """
    valid = df[df.valid].copy()

    # Identical pixels with two different labels: the true label is unknown, drop all.
    label_count = valid.groupby("sha").label.nunique()
    conflicts = set(label_count[label_count > 1].index)
    conflict_files = valid[valid.sha.isin(conflicts)].path.tolist()
    valid = valid[~valid.sha.isin(conflicts)]

    exact_files = valid[valid.sha.duplicated()].path.tolist()
    clean = valid.drop_duplicates("sha").reset_index(drop=True)

    # Union-find: connect images whose fingerprints are nearly the same.
    parent = list(range(len(clean)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hashes = np.array(clean.phash.tolist(), dtype=np.uint64)
    flipped = np.array(clean.flip_phash.tolist(), dtype=np.uint64)

    def distances(value, others):
        xor = np.bitwise_xor(others, value)
        return np.unpackbits(xor.view(np.uint8).reshape(len(others), 8), axis=1).sum(axis=1)

    for i in range(len(clean) - 1):
        rest = hashes[i + 1:]
        close = np.minimum(distances(hashes[i], rest),
                           distances(flipped[i], rest)) <= NEAR_DUPLICATE_DISTANCE
        for offset in np.nonzero(close)[0]:
            parent[find(i + 1 + int(offset))] = find(i)

    clean["group"] = [find(i) for i in range(len(clean))]
    sizes = clean.group.value_counts()
    mixed = clean.groupby("group").label.nunique()
    report = {
        "files_found": len(df),
        "corrupted": df[~df.valid].path.tolist(),
        "exact_duplicates_removed": exact_files,
        "conflicting_label_files_removed": conflict_files,
        "near_duplicate_groups": int((sizes > 1).sum()),
        "largest_group_size": int(sizes.max()),
        "near_groups_with_mixed_labels": int((mixed > 1).sum()),
        "images_kept": len(clean),
    }
    return clean, report


# ---------------- Stage 3: stratified, group-aware split ----------------
def split_dataset(clean: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """70/15/15 split that keeps class balance and never divides a duplicate group."""
    groups = [g for _, g in clean.groupby("group")]
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)           # place large groups first (stable sort)

    totals = clean.label.value_counts()
    target = {s: {c: totals.get(c, 0) * r for c in CLASS_NAMES}
              for s, r in SPLIT_RATIOS.items()}
    current = {s: {c: 0 for c in CLASS_NAMES} for s in SPLIT_RATIOS}

    result = clean.copy()
    result["split"] = ""
    for group in groups:
        counts = group.label.value_counts()
        # Choose the split that is still missing the largest share of these classes.
        best = max(SPLIT_RATIOS, key=lambda s: sum(
            n * (target[s][c] - current[s][c]) / max(target[s][c], 1)
            for c, n in counts.items()))
        for c, n in counts.items():
            current[best][c] += n
        result.loc[group.index, "split"] = best
    return result


def copy_split_files(table: pd.DataFrame, destination=SPLIT_DIR):
    """Copy the images into split_dataset/<split>/<class>/ (originals stay untouched)."""
    destination = Path(destination)
    for split in SPLIT_RATIOS:
        for name in CLASS_NAMES:
            folder = destination / split / name
            shutil.rmtree(folder, ignore_errors=True)    # avoids leftovers from old runs
            folder.mkdir(parents=True)
            (folder / ".gitkeep").touch()
    for number, row in enumerate(table.itertuples()):
        source = Path(row.path)
        shutil.copy2(source, destination / row.split / row.label / f"{number:05d}_{source.name}")


def load_split(split: str, root=SPLIT_DIR):
    """Load one split as (images uint8 N x 224 x 224 x 3, labels, file paths)."""
    images, labels, paths = [], [], []
    for index, name in enumerate(CLASS_NAMES):
        for path in sorted((Path(root) / split / name).glob("*")):
            if path.suffix.lower() in EXTENSIONS:
                images.append(resize_image(read_rgb(path)))
                labels.append(index)
                paths.append(str(path))
    if not images:
        raise FileNotFoundError(f"The '{split}' split is empty. Run data_preprocessing.py first.")
    return np.stack(images), np.array(labels, dtype="float32"), paths


# ---------------- Stage 2: visualisation ----------------
def plot_distribution(table: pd.DataFrame, out=RESULTS_DIR / "dataset_distribution.png"):
    counts = pd.crosstab(table.split, table.label).reindex(index=list(SPLIT_RATIOS))
    ax = counts.plot(kind="bar", rot=0, figsize=(7, 4))
    for bars in ax.containers:
        ax.bar_label(bars)
    ax.set(title="Images per split and class", xlabel="", ylabel="Number of images")
    plt.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()


def plot_samples(table: pd.DataFrame, out=RESULTS_DIR / "sample_images.png", per_class=5):
    """Show random TRAINING images from each class, after resizing."""
    fig, axes = plt.subplots(len(CLASS_NAMES), per_class, figsize=(2.6 * per_class, 5.6))
    for row, name in enumerate(CLASS_NAMES):
        pool = table[(table.label == name) & (table.split == "train")]
        chosen = pool.sample(min(per_class, len(pool)), random_state=SEED)
        for ax in axes[row]:
            ax.axis("off")
        for ax, path in zip(axes[row], chosen.path):
            ax.imshow(resize_image(read_rgb(path)))
            ax.set_title(name)
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close()


def save_label_review_sheets(table: pd.DataFrame, out=RESULTS_DIR / "label_review"):
    """Contact sheets (40 images each) so that a person can check the labels."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in CLASS_NAMES:
        paths = table[table.label == name].path.tolist()
        for page, start in enumerate(range(0, len(paths), 40), 1):
            fig, axes = plt.subplots(5, 8, figsize=(16, 11))
            for ax in axes.flat:
                ax.axis("off")
            for ax, path in zip(axes.flat, paths[start:start + 40]):
                ax.imshow(resize_image(read_rgb(path)))
                ax.set_title(Path(path).name[:18], fontsize=7)
            fig.suptitle(f"Label: {name} (page {page})")
            plt.tight_layout()
            plt.savefig(out / f"{name}_{page:02d}.png", dpi=80)
            plt.close(fig)


def prepare_dataset(source=ORIGINAL_DIR, review_sheets=False) -> pd.DataFrame:
    """Run stages 1-3 and save the reports."""
    RESULTS_DIR.mkdir(exist_ok=True)
    df = scan_dataset(source)
    print("Files per class (before cleaning):\n", df.label.value_counts().to_string())
    for name in CLASS_NAMES:
        found = int((df.label == name).sum())
        if found != EXPECTED_PER_CLASS:
            print(f"WARNING: {name} has {found} files, expected {EXPECTED_PER_CLASS}.")

    clean, report = group_duplicates(df)
    lines = []
    for key, value in report.items():
        if isinstance(value, list):
            lines.append(f"{key}: {len(value)}")
            lines += [f"    {Path(v).name}" for v in value]
        else:
            lines.append(f"{key}: {value}")
    (RESULTS_DIR / "dataset_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line for line in lines if not line.startswith("    ")))

    table = split_dataset(clean)
    copy_split_files(table)
    table[["path", "label", "split", "group", "sha"]].assign(
        path=table.path.map(lambda p: Path(p).name)).to_csv(RESULTS_DIR / "splits.csv", index=False)
    print("\nImages per split:\n", pd.crosstab(table.split, table.label).to_string())

    plot_distribution(table)
    plot_samples(table)
    if review_sheets:
        save_label_review_sheets(table)
    return table


if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Validate and split the dataset.")
    parser.add_argument("--zip", help="downloaded dataset ZIP to extract first")
    parser.add_argument("--source", default=str(ORIGINAL_DIR), help="folder with the raw images")
    parser.add_argument("--review", action="store_true", help="also save label review sheets")
    args = parser.parse_args()
    if args.zip:
        extract_zip(args.zip, args.source)
    sns.set_theme()
    prepare_dataset(args.source, args.review)
