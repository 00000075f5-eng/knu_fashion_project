# coding: utf-8
r"""
[실험 4-2] 하이퍼파라미터: 학습률 확인 실험 (hyperparameter_search.py 결과 검증)

hyperparameter_search.py(훈련 1만 장, 10에폭, 시드 1개)의 상위 결과는 학습률 0.0005~0.001 근처였다.
짧은 탐색에서는 순위가 우연히 바뀔 수 있으므로, 후보 학습률을 최종 모델과 같은 조건으로 길게 학습해
시드 여러 개의 평균으로 다시 비교한다.

- 바꾸는 것 : 학습률 {0.0005, 0.001, 0.0025}
               (0.0005, 0.001: 탐색 상위 범위 / 0.0025: 지금 최종 모델에서 쓰는 값, 비교용)
- 고정하는 것: 구조 784 → 256 → 256 → 256 → 10, Adam, He 초깃값, 배치 정규화, 드롭아웃 0.2,
               가중치 감소 1e-7 (탐색에서 영향이 거의 없었으므로 하나로 고정), 배치 100, 20에폭
- 데이터    : 최종 모델과 같다. 훈련 50,000 / 검증 10,000 (분할 시드 0 고정)
- 시드       : 학습용 시드 0, 1, 2 (가중치 초깃값, 미니배치, 드롭아웃이 달라짐. 데이터 분할은 그대로)
- 비교 기준  : 에폭별 검증 정확도 중 "가장 좋았던 에폭"의 값을 시드별로 구한 뒤 평균 ± 표준편차
- 검증 데이터로만 비교하고, 시험 데이터는 쓰지 않는다

실행: C:\dev\GitHub\knu_fashion_project 폴더에서  python team_project/experiments/4_hyperparameter/compare_lr.py
결과: 화면에 결과 표, compare_lr.png 저장
"""
import sys, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, os.pardir)
sys.path.append(ROOT)  # 프로젝트 최상위 폴더를 경로에 추가 (common, dataset을 가져오기 위해)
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
learning_rates = [0.0005, 0.001, 0.0025]
seeds = [0, 1, 2]
hidden_size_list = [256, 256, 256]
weight_decay = 1e-7
max_epochs = 20
batch_size = 100
train_size = x_train.shape[0]
iter_per_epoch = int(max(train_size / batch_size, 1))   # 500
iters_num = max_epochs * iter_per_epoch                  # 10,000

train_acc = {lr: [] for lr in learning_rates}   # 시드별 에폭마다 훈련 정확도
val_acc = {lr: [] for lr in learning_rates}     # 시드별 에폭마다 검증 정확도

for seed in seeds:
    print("=========== seed", seed, "===========")
    for lr in learning_rates:
        np.random.seed(seed)   # 학습용 시드 (데이터 분할에는 영향 없음)
        network = MultiLayerNetExtend(input_size=784, hidden_size_list=hidden_size_list, output_size=10,
                                      activation='relu', weight_init_std='he',
                                      weight_decay_lambda=weight_decay,
                                      use_dropout=True, dropout_ration=0.2, use_batchnorm=True)
        optimizer = Adam(lr=lr)
        tr_list, va_list = [], []

        for i in range(iters_num):
            batch_mask = np.random.choice(train_size, batch_size)          # 1단계: 미니배치
            x_batch = x_train[batch_mask]
            t_batch = t_train[batch_mask]
            grads = network.gradient(x_batch, t_batch)                     # 2단계: 기울기 (오차역전파)
            optimizer.update(network.params, grads)                        # 3단계: 갱신 (Adam)

            if (i + 1) % iter_per_epoch == 0:   # 1에폭 학습이 끝날 때마다 기록 (훈련 정확도는 시간 절약을 위해 1만 장만)
                tr_list.append(network.accuracy(x_train[:10000], t_train[:10000]))
                va_list.append(network.accuracy(x_val, t_val))

        train_acc[lr].append(tr_list)
        val_acc[lr].append(va_list)
        print("lr", lr, "| best val", round(max(va_list), 4),
              "(에폭", int(np.argmax(va_list)) + 1, ") | 마지막 val", round(va_list[-1], 4), flush=True)

# ── 학습률별 요약: 시드마다 "가장 좋았던 에폭"의 검증 정확도를 구한 뒤 시드 평균 ──
best_mean, best_std, best_epoch, gap = {}, {}, {}, {}
for lr in learning_rates:
    va = np.array(val_acc[lr])           # (시드, 에폭)
    tr = np.array(train_acc[lr])
    best_idx = va.argmax(axis=1)         # 시드별 최고 에폭
    best_va = va.max(axis=1)
    best_tr = tr[np.arange(len(seeds)), best_idx]
    best_mean[lr] = best_va.mean()
    best_std[lr] = best_va.std()
    best_epoch[lr] = best_idx.mean() + 1
    gap[lr] = (best_tr - best_va).mean()

# ── 결과 표 (검증 정확도 높은 순) ──
print("\n=========== 학습률 비교 결과 (가장 좋았던 에폭의 val, 시드 " + str(len(seeds)) + "개 평균) ===========")
print("학습률 | best val 평균 ± 표준편차 | 평균 best 에폭 | train−val 차이")
for lr in sorted(learning_rates, key=lambda k: -best_mean[k]):
    print(str(lr).rjust(6), "|",
          format(best_mean[lr] * 100, '.2f') + "% ± " + format(best_std[lr] * 100, '.2f') + "%p", "|",
          format(best_epoch[lr], '.1f'), "|",
          format(gap[lr] * 100, '.2f') + "%p")
best_lr = max(learning_rates, key=lambda k: best_mean[k])
print("\n검증 기준 최고 학습률:", best_lr, "(" + format(best_mean[best_lr] * 100, '.2f') + "%)")

# ── 그래프: 왼쪽 에폭별 검증 정확도(시드 평균), 오른쪽 학습률별 best val(± 표준편차) ──
plt.figure(figsize=(12, 4.5))

plt.subplot(1, 2, 1)
epochs = np.arange(1, max_epochs + 1)
for lr in learning_rates:
    plt.plot(epochs, np.array(val_acc[lr]).mean(axis=0), marker='o', markersize=3, label='lr ' + str(lr))
plt.xlabel("epochs")
plt.ylabel("validation accuracy (mean of seeds)")
plt.title("Validation accuracy by epoch")
plt.legend(loc='lower right')

plt.subplot(1, 2, 2)
labels = [str(lr) for lr in learning_rates]
means = [best_mean[lr] * 100 for lr in learning_rates]
stds = [best_std[lr] * 100 for lr in learning_rates]
plt.bar(labels, means, yerr=stds, capsize=5)
plt.ylim(min(means) - 1, max(means) + 0.5)
for j, m in enumerate(means):
    plt.text(j, m + 0.05, format(m, '.2f'), ha='center', va='bottom')
plt.xlabel("learning rate")
plt.ylabel("best validation accuracy (%)")
plt.title("Best-epoch val accuracy (" + str(len(seeds)) + " seeds)")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'compare_lr.png'), dpi=100)
plt.show()
