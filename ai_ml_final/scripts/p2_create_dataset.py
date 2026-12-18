
from pathlib import Path
import json

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T, 33, 3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(
        data, columns=["frame", "landmark", "x", "y", "z", "visibility"]
    )

    pts_seq = []

    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values
        pts_seq.append(pts)

    return np.array(pts_seq)


def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: 시퀀스 목록. 각 시퀀스의 크기는 (SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def split_video_paths(paths, rng):
    """Split by video, not by individual sequence."""
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


# [추가 1] 30프레임 구간마다 어깨 방향을 기준으로 3D 좌표를 회전
def normalize_direction(windows):
    points = windows.reshape(-1, SEQ_LENGTH, 33, 3).copy()

    # 11번은 왼쪽 어깨, 12번은 오른쪽 어깨
    shoulder_axis = (points[:, :, 12] - points[:, :, 11]).mean(axis=1)
    angle = np.arctan2(shoulder_axis[:, 2], shoulder_axis[:, 0])

    # 어깨 벡터의 수평 성분이 거의 0이면 그 구간은 회전하지 않음
    horizontal_length = np.hypot(shoulder_axis[:, 0], shoulder_axis[:, 2])
    angle[horizontal_length < 1e-6] = 0

    cosine = np.cos(angle)[:, None, None]
    sine = np.sin(angle)[:, None, None]
    x = points[..., 0].copy()
    z = points[..., 2].copy()

    # Y축을 기준으로 회전하므로 높이 좌표 y는 유지
    points[..., 0] = cosine * x + sine * z
    points[..., 2] = -sine * x + cosine * z

    return points.reshape(windows.shape)


def build_dataset():
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        paths = sorted(class_dir.glob("*.npz"))

        train_paths, val_paths = split_video_paths(paths, rng)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)
                sequences = create_sequences(motion)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    # [추가 2] 방향을 보정한 학습·검증 배열을 저장
    X_train = normalize_direction(X_train)
    X_val = normalize_direction(X_val)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()