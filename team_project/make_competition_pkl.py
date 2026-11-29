# coding: utf-8
r"""
[대회 제출 준비] Competition용 pkl 만들기 + 대회 리허설 (한 파일로 합침)

우리 모델은 0~1로 정규화한 입력(픽셀 ÷ 255)으로 학습했다.
그런데 교수님의 Competition_Code_NeuralNet.py는 test_data.pkl의 0~255 원본 픽셀을 정규화 없이 그대로 넣는다.
(김예원 님이 모의 Competition 코드로 확인한 내용)

그래서 첫 번째 Affine 층의 가중치 W1을 255로 나눠 둔다.
    원본 픽셀 · (W1 / 255) = (원본 픽셀 / 255) · W1 = 정규화 입력 · W1
첫 층의 결과가 정규화 입력을 넣었을 때와 완전히 같아지므로, 나머지 층(배치 정규화, ReLU, ...)도 똑같이 계산된다.
다시 학습할 필요 없이, 저장된 모델의 W1만 바꾸면 된다.

순서
  1. network_Team5.pkl (0~1 입력용, fashion_example_model.py가 만든 파일) 불러오기  → 이 파일은 그대로 둔다
  2. W1 ÷ 255 변환 → network_Team5_competition.pkl (0~255 입력용, 제출용) 저장
  3. 변환 확인: 시험 1만 장에서 "원래 모델 + 0~1 입력"과 "변환 모델 + 0~255 입력"의 예측이 모두 같은지
                하나라도 다르면 오류를 내고 파일을 지운다
  4. 대회 리허설: 저장한 파일만 불러와, 평가 코드처럼 원본 픽셀을 그대로 넣어 200장 정확도 5회

제출할 때는 network_Team5_competition.pkl 을 network_Team5.pkl 이라는 이름으로 낸다.
최종 모델을 다시 학습해 network_Team5.pkl 이 바뀌면, 이 파일을 다시 실행한다.

실행: C:\dev\GitHub\knu_fashion_project 폴더에서  python team_project/make_competition_pkl.py
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))  # 부모 디렉터리(프로젝트 최상위)를 경로에 추가
import pickle
import copy
import numpy as np
from dataset.fashion_mnist import load_fashion_mnist

TEAM_NO = '5'
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(SAVE_DIR, 'network_Team' + TEAM_NO + '.pkl')                # 0~1 입력용 (원래 모델)
dst_path = os.path.join(SAVE_DIR, 'network_Team' + TEAM_NO + '_competition.pkl')    # 0~255 입력용 (제출용)


def clear_cache(net):
    """계층들이 순전파 때 기억해 둔 중간값(입력 x, mask 등)을 지운다. (fashion_example_model.py와 같은 함수)
    지우지 않고 pickle로 저장하면 그 데이터까지 들어가 파일이 커진다."""
    for layer in list(net.layers.values()) + [net.last_layer]:
        for name in ('x', 'original_x_shape', 'mask', 'out', 'dW', 'db', 'xc', 'xn',
                     'std', 'batch_size', 'input_shape', 'dgamma', 'dbeta', 'y', 't', 'loss'):
            if hasattr(layer, name):
                setattr(layer, name, None)


# ── 1. 원래 모델 불러오기 (0~1 입력용) ──
with open(src_path, 'rb') as f:
    network = pickle.load(f)
print("불러온 모델:", os.path.basename(src_path), "(" + type(network).__name__ + ")")

# ── 2. 복사한 뒤 첫 층 가중치 W1을 255로 나눠서 저장 ──
competition_network = copy.deepcopy(network)
competition_network.params['W1'] = competition_network.params['W1'] / 255.0
competition_network.layers['Affine1'].W = competition_network.params['W1']   # 계층이 쓰는 W1도 같은 배열로 맞춘다

clear_cache(competition_network)
with open(dst_path, 'wb') as f:
    pickle.dump(competition_network, f)
print("저장:", os.path.basename(dst_path), "(" + format(os.path.getsize(dst_path) / 1e6, '.1f') + " MB)")

# ── 시험 데이터: 0~1 정규화 버전과 0~255 원본 버전 (레이블은 평가 코드처럼 정수) ──
(x_train, t_train), (x_norm, t_test) = load_fashion_mnist(normalize=True)
(x_train, t_train), (x_raw, t_test) = load_fashion_mnist(normalize=False)

# ── 3. 변환 확인: 저장한 파일을 다시 불러와, 원래 모델과 예측이 완전히 같은지 본다 ──
with open(dst_path, 'rb') as f:
    loaded = pickle.load(f)

pred_original = np.argmax(network.predict(x_norm, train_flg=False), axis=1)     # 원래 모델 + 0~1 입력
pred_converted = np.argmax(loaded.predict(x_raw, train_flg=False), axis=1)      # 변환 모델 + 0~255 입력
n_diff = int(np.sum(pred_original != pred_converted))

print("\n[변환 확인] 시험 데이터 10,000장")
print("  원래 모델 + 0~1 입력      accuracy:", round(float(np.mean(pred_original == t_test)), 4))
print("  변환 모델 + 0~255 입력    accuracy:", round(float(np.mean(pred_converted == t_test)), 4))
print("  예측이 다른 이미지 수:", n_diff)

if n_diff != 0:
    os.remove(dst_path)
    raise ValueError("변환 전후 예측이 다릅니다. Competition용 파일을 지웠습니다.")
print("  → 변환 성공: 원본 픽셀을 넣어도 원래 모델과 똑같이 예측합니다.")

# ── 4. 대회 리허설: 저장한 pkl만 가지고, 평가 코드처럼 원본 픽셀을 그대로 넣는다 ──
#    평가 코드:  accuracy = network.accuracy(x_test, t_test)
print("\n[대회 리허설] network_Team5_competition.pkl + 0~255 원본 픽셀 (픽셀 값 범위:", x_raw.min(), "~", x_raw.max(), ")")
np.random.seed(0)
for trial in range(5):
    mask = np.random.choice(x_raw.shape[0], 200, replace=False)
    acc = loaded.accuracy(x_raw[mask], t_test[mask])
    print("  200장 시험", trial + 1, "회차 | accuracy:", acc, "(" + str(int(round(acc * 200))) + "개 정답)")

# ── 주의: 평가 코드가 정규화(÷255)한 데이터를 넣는다면? (이 모델은 원본 픽셀 전용) ──
acc_wrong = loaded.accuracy(x_raw[mask] / 255.0, t_test[mask])
print("\n[주의] 제출용 모델에 0~1로 정규화한 데이터를 넣었을 때 accuracy:", acc_wrong)
print("       → 대회 데이터가 정규화돼 있다면 변환 전 모델(network_Team5.pkl)을 내야 한다.")
