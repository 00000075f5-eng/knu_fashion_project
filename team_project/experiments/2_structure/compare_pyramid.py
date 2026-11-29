# coding: utf-8
r"""
[실험 2-추가] 구조: 균일형 vs 피라미드형 비교 (은닉층 3개, 첫 층 너비 256)

구조 실험에서 은닉층 3개 × 너비 256(균일형)이 가장 좋았다.
같은 깊이와 첫 층 너비에서, 뒤쪽 층으로 갈수록 뉴런을 줄이는 피라미드형과 비교한다.

- 바꾸는 것 : 은닉층 구조 3가지
               256 - 256 - 256 (균일형)
               256 - 256 - 128 (마지막 층만 줄임)
               256 - 128 - 64  (층마다 절반, 피라미드형)
- 고정하는 것: compare_depth_width.py와 똑같다
               Adam(lr=0.001), He 초깃값, 배치 정규화, 드롭아웃 0.2, 가중치 감소 5e-7, 배치 100, 20에폭
- 데이터    : 훈련 50,000 / 검증 10,000 (분할 시드 0 고정)
- 시드       : 학습용 시드 0, 1 (compare_depth_width.py와 같음)
- 비교 기준  : 에폭별 검증 정확도 중 "가장 좋았던 에폭"의 값, 시드 평균 ± 표준편차
               (구조마다 가중치 수도 함께 출력해, 차이가 "모양" 때문인지 "크기" 때문인지 같이 본다)
- 검증 데이터로만 비교하고, 시험 데이터는 쓰지 않는다

실행: C:\dev\GitHub\knu_fashion_project 폴더에서  python team_project/experiments/2_structure/compare_pyramid.py
결과: 화면에 결과 표, compare_pyramid.png 저장
"""
import sys, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, os.pardir)
sys.path.append(ROOT)  # 프로젝트 최상위 폴더(3단계 위)를 경로에 추가 (common, dataset을 가져오기 위해)
import numpy as np
import matplotlib.pyplot as plt
from dataset.fashion_mnist import load_fashion_mnist
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.optimizer import Adam
from common.util import shuffle_dataset

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── 데이터: 최종 모델과 똑같이 훈련 50,000 / 검증 10,000으로 나눈다 (분할 시드 0 고정) ──
np.random.seed(0)
(x_train, t_train), (x_test, t_test) = load_fashion_mnist(normalize=True, one_hot_label=True)
x_train, t_train = shuffle_dataset(x_train, t_train)
validation_num = 10000
x_val, t_val = x_train[:validation_num], t_train[:validation_num]
x_train, t_train = x_train[validation_num:], t_train[validation_num:]

# ── 실험 설정 ──
structures = [(256, 256, 256), (256, 256, 128), (256, 128, 64)]
seeds = [0, 1]
max_epochs = 20
batch_size = 100
train_size = x_train.shape[0]
iter_per_epoch = int(max(train_size / batch_size, 1))   # 500
iters_num = max_epochs * iter_per_epoch                  # 20에폭 = 10,000

def name(s):
    return '-'.join(str(n) for n in s)

# 구조별 가중치 수 (W만 센다. 784 → 은닉층들 → 10)
n_weights = {}
for s in structures:
    sizes = [784] + list(s) + [10]
    n_weights[s] = sum(sizes[k] * sizes[k + 1] for k in range(len(sizes) - 1))

train_acc = {s: [] for s in structures}   # 시드별 에폭마다 훈련 정확도
val_acc = {s: [] for s in structures}     # 시드별 에폭마다 검증 정확도

for seed in seeds:
    print("=========== seed", seed, "===========")
    for s in structures:
        np.random.seed(seed)   # 학습용 시드 (데이터 분할에는 영향 없음)
        network = MultiLayerNetExtend(input_size=784, hidden_size_list=list(s), output_size=10,
                                      activation='relu', weight_init_std='he',
                                      weight_decay_lambda=5e-7,
                                      use_dropout=True, dropout_ration=0.2, use_batchnorm=True)
        optimizer = Adam(lr=0.001)
        tr_list, va_list = [], []

        for i in range(iters_num):
            batch_mask = np.random.choice(train_size, batch_size)          # 1단계: 미니배치
            x_batch = x_train[batch_mask]
            t_batch = t_train[batch_mask]
            grads = network.gradient(x_batch, t_batch)                     # 2단계: 기울기 (오차역전파)
            optimizer.update(network.params, grads)                        # 3단계: 갱신 (Adam)

            if (i + 1) % iter_per_epoch == 0:   # 1에폭마다 기록 (훈련 정확도는 시간 절약을 위해 1만 장만)
                tr_list.append(network.accuracy(x_train[:10000], t_train[:10000]))
                va_list.append(network.accuracy(x_val, t_val))

        train_acc[s].append(tr_list)
        val_acc[s].append(va_list)
        print(name(s), "| best val", round(max(va_list), 4),
              "(에폭", int(np.argmax(va_list)) + 1, ") | 마지막 val", round(va_list[-1], 4), flush=True)

# ── 구조별 요약: 시드마다 "가장 좋았던 에폭"의 검증 정확도를 구한 뒤 시드 평균 ──
best_mean, best_std, best_epoch, gap = {}, {}, {}, {}
for s in structures:
    va = np.array(val_acc[s])            # (시드, 에폭)
    tr = np.array(train_acc[s])
    best_idx = va.argmax(axis=1)         # 시드별 최고 에폭
    best_va = va.max(axis=1)
    best_tr = tr[np.arange(len(seeds)), best_idx]
    best_mean[s] = best_va.mean()
    best_std[s] = best_va.std()
    best_epoch[s] = best_idx.mean() + 1
    gap[s] = (best_tr - best_va).mean()

# ── 결과 표 ──
print("\n=========== 균일형 vs 피라미드형 (가장 좋았던 에폭의 val, 시드 " + str(len(seeds)) + "개 평균) ===========")
print("구조          | 가중치 수 | best val 평균 ± 표준편차 | 평균 best 에폭 | train−val 차이")
for s in structures:
    print(name(s).ljust(13), "|", format(n_weights[s], ',').rjust(8), "|",
          format(best_mean[s] * 100, '.2f') + "% ± " + format(best_std[s] * 100, '.2f') + "%p", "|",
          format(best_epoch[s], '.1f'), "|",
          format(gap[s] * 100, '.2f') + "%p")
best_s = max(structures, key=lambda k: best_mean[k])
print("\n검증 기준 최고 구조:", name(best_s), "(" + format(best_mean[best_s] * 100, '.2f') + "%)")

# ── 그래프: 왼쪽 구조별 best val(± 표준편차, 가중치 수 표시), 오른쪽 에폭별 검증 정확도(시드 평균) ──
plt.figure(figsize=(12, 4.5))

plt.subplot(1, 2, 1)
labels = [name(s) for s in structures]
means = [best_mean[s] * 100 for s in structures]
stds = [best_std[s] * 100 for s in structures]
plt.bar(labels, means, yerr=stds, capsize=5)
plt.ylim(min(means) - 1, max(means) + 0.5)
for j, s in enumerate(structures):
    plt.text(j, means[j] + 0.05, format(means[j], '.2f') + "\n(" + format(n_weights[s], ',') + " W)",
             ha='center', va='bottom', fontsize=9)
plt.xlabel("hidden layers")
plt.ylabel("best validation accuracy (%)")
plt.title("Uniform vs pyramid (" + str(len(seeds)) + " seeds)")

plt.subplot(1, 2, 2)
epochs = np.arange(1, max_epochs + 1)
for s in structures:
    plt.plot(epochs, np.array(val_acc[s]).mean(axis=0), marker='o', markersize=3, label=name(s))
plt.xlabel("epochs")
plt.ylabel("validation accuracy (mean of seeds)")
plt.title("Validation accuracy by epoch")
plt.legend(loc='lower right')

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'compare_pyramid.png'), dpi=100)
plt.show()
