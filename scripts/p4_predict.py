
from pathlib import Path
import sys
import json
from importlib import import_module

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import PoseViser

# 학습에 사용한 모델 불러오기
ActionMLP = import_module("p3_train_mlp").ActionMLP

# [추가 1] p2에서 학습·검증 데이터에 적용한 방향 보정 함수 불러오기
normalize_direction = import_module("p2_create_dataset").normalize_direction

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

# 테스트할 키포인트 파일
INPUT_PATH = ROOT / "data" / "test_keypoints" / "downward_dog" / "downdog.npz"

SEQ_LENGTH = 30
STRIDE = 15


def load_raw_keypoints(npz_path):
    """Load MediaPipe keypoints: (T, 33, 3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]

    df = pd.DataFrame(
        data,
        columns=["frame", "landmark", "x", "y", "z", "visibility"],
    )

    frames = []

    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        points = group[["x", "y", "z"]].to_numpy(dtype=np.float32)

        if points.shape == (33, 3):
            frames.append(points)

    return np.asarray(frames, dtype=np.float32)


def create_sequences(motion):
    """Convert (T, 33, 3) to (N, 30, 99)."""
    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")

    return np.asarray(sequences, dtype=np.float32)


def export_unity_csv(motion, output_path):
    """Export (T, 33, 3) keypoints to a Unity-compatible CSV."""
    rows = []
    num_frames, num_landmarks, _ = motion.shape

    for frame in range(num_frames):
        for landmark in range(num_landmarks):
            x, y, z = motion[frame, landmark]
            rows.append([frame, landmark, x, y, z, 1.0])

    df = pd.DataFrame(
        rows,
        columns=["frame", "landmark", "x", "y", "z", "visibility"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 클래스 라벨 불러오기
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {class_id: label for label, class_id in labels.items()}

    # 학습된 모델 불러오기
    model = ActionMLP(num_classes=len(labels)).to(device)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    # 테스트 키포인트를 30프레임 구간으로 변환
    motion = load_raw_keypoints(INPUT_PATH)
    sequences = create_sequences(motion)

    # [추가 2] 모델에 넣기 전에 학습과 같은 방향 보정 적용
    sequences = normalize_direction(sequences)

    X = torch.from_numpy(sequences).to(device)

    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    # 구간별 확률을 평균해 영상 전체의 자세 결정
    avg_probabilities = probabilities.mean(dim=0)
    predicted_id = avg_probabilities.argmax().item()
    predicted_label = id_to_label[predicted_id]

    print(f"\nInput: {INPUT_PATH.name}")
    print(f"Frames: {len(motion)}")
    print(f"Sequences: {len(sequences)}")

    print("\nPrediction probabilities:")
    for i, probability in enumerate(avg_probabilities):
        print(f"  {id_to_label[i]}: {probability.item():.4f}")

    print(f"\nPredicted action: {predicted_label}")

    # Unity CSV와 Viser에는 영상의 원래 키포인트 사용
    output_path = (
        ROOT / "data" / "output" / f"{INPUT_PATH.stem}_{predicted_label}.csv"
    )
    export_unity_csv(motion, output_path)

    vis = PoseViser(fps=30)

    vis.server.gui.add_text(
        "Predicted Action",
        initial_value=predicted_label,
        disabled=True,
    )

    vis.server.gui.add_number(
        "Confidence",
        initial_value=float(avg_probabilities[predicted_id].item()),
        disabled=True,
    )

    vis.play_sequence(motion)


if __name__ == "__main__":
    main()