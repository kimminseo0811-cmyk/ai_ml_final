from pathlib import Path
from importlib import import_module
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"

# 현재 p2가 저장한 방향 보정 검증 데이터를 사용
X_VAL_PATH = DATA_DIR / "X_val.npy"

# 클래스 번호 순서대로 이름을 가져오기
with (DATA_DIR / "labels.json").open(encoding="utf-8") as file:
    labels = json.load(file)

class_ids = sorted(labels.values())
id_to_label = {class_id: name for name, class_id in labels.items()}
display_names = {
    "cobra_pose": "코브라",
    "downward_dog": "다운독",
    "warrior_ii": "전사 II",
}
class_names = [
    display_names.get(id_to_label[class_id], id_to_label[class_id])
    for class_id in class_ids
]

# 검증 입력과 실제 라벨 불러오기
X_val = np.load(X_VAL_PATH).astype(np.float32)
y_true = np.load(DATA_DIR / "y_val.npy")

# 학습된 p3 모델 불러오기
ActionMLP = import_module("p3_train_mlp").ActionMLP
model = ActionMLP(num_classes=len(labels))
model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
)
model.eval()

# 30프레임 구간마다 예측 라벨 계산
with torch.inference_mode():
    logits = model(torch.from_numpy(X_val))
    y_pred = logits.argmax(dim=1).numpy()

# 행은 실제 클래스, 열은 예측 클래스
cm = confusion_matrix(y_true, y_pred, labels=class_ids)
print(cm)
print(f"검증 정확도: {(y_true == y_pred).mean():.1%}")

# 그림 저장 및 표시
plt.rcParams["font.family"] = "Malgun Gothic"
fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
    ax=ax, cmap="Blues", values_format="d", colorbar=False
)
ax.set_title("검증 데이터 혼동 행렬")
ax.set_xlabel("예측 자세")
ax.set_ylabel("실제 자세")

output_dir = ROOT / "results"
output_dir.mkdir(exist_ok=True)
fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
plt.show()