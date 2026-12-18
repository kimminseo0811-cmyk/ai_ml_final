# MediaPipe와 MLP를 활용한 홈요가 자세 분류

영상에서 추출한 MediaPipe 3D 관절 좌표를 사용해 코브라, 다운독, 전사 II 자세를 분류합니다. 최종 모델은 30프레임 구간마다 양쪽 어깨를 잇는 방향을 기준으로 좌표를 보정합니다.

## 1. 실행 환경 및 설치

사용한 Python 버전은 **3.9.25**입니다. `README.md`, `requirements.txt`, `scripts/`가 있는 프로젝트 폴더에서 아래 명령을 실행합니다.

```powershell
python -m pip install -r requirements.txt
```

## 2. 데이터 구성 및 학습

- 학습·검증용 키포인트는 `data/raw_keypoints/<클래스명>/`에 있습니다.
- 테스트용 키포인트는 `data/test_keypoints/<클래스명>/`에 있습니다.
- 클래스 폴더 이름은 `cobra_pose`, `downward_dog`, `warrior_ii`입니다.

원본 영상의 3D 키포인트를 추출할 때는 `scripts/p1_create_raw_keypoints.py`를 사용합니다. `scripts/p1_2_post_processing.py`는 추출된 관절 좌표를 Viser에서 확인하는 데 사용했습니다.

저장소에 포함된 `.npz` 파일로 데이터셋을 만들고 모델을 학습하려면 아래 순서로 실행합니다.

```powershell
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
```

`p2`는 클립 단위로 학습·검증 데이터를 분리한 뒤, 30프레임 구간을 15프레임 간격으로 생성하고 방향을 보정합니다. `p3`는 MLP를 학습하고 검증 성능이 가장 좋은 모델을 `checkpoints/best_mlp.pth`에 저장합니다.

## 3. 데모 실행

`scripts/p4_predict.py`의 `INPUT_PATH`에 테스트할 `.npz` 파일을 지정합니다. 다운독 영상의 예시는 다음과 같습니다.

```python
INPUT_PATH = ROOT / "data" / "test_keypoints" / "downward_dog" / "downdog.npz"
```

```powershell
python scripts/p4_predict.py
```

`p4`는 학습과 같은 방향 보정을 적용하고, 30프레임 구간별 예측 확률을 평균해 영상의 자세를 결정합니다. 터미널의 `Predicted action`에서 결과를 확인할 수 있습니다. 관절 움직임도 보려면 터미널에 표시된 Viser 주소를 브라우저에서 엽니다.

## 4. 혼동 행렬 생성

```powershell
python scripts/plot_confusion_matrix.py
```

방향 보정된 검증 데이터와 저장된 모델로 혼동 행렬을 생성하고 `results/confusion_matrix.png`에 저장합니다.

## 5. 결과 요약

- **최고 검증 정확도** — 베이스라인 MLP 83.9%, 가중치 감쇠 적용 83.9%, 가중치 감쇠와 방향 보정 적용 100.0%
- **최종 모델 검증** — 검증 클립 3편에서 추출한 30프레임 구간 31개 중 31개 정답
- **독립 테스트** — 학습에 사용하지 않은 직접 촬영 영상 3편 중 3편 정답