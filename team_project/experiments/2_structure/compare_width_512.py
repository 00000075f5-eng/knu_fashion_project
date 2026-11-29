# coding: utf-8
r"""
[실험 2-추가] 구조: 너비 512 확인 실험 (은닉층 3개, 4개)

compare_depth_width.py(20에폭, compare_depth_width_20ep.png)에서 너비 64 → 128 → 256으로 갈수록
검증 정확도가 계속 올랐다. 너비 256이 한계인지 보려고, 가장 좋았던 깊이(은닉층 3개, 4개)에서
너비 512를 같은 조건으로 학습해 256과 비교한다.

- 바꾸는 것 : 은닉층 3개, 4개 × 너비 512
- 비교 대상 : 같은 조건의 너비 256 결과 (compare_depth_width_20ep.png 값을 아래 REF_256에 적어 둠)
- 고정하는 것: compare_depth_width.py와 똑같다
               Adam(lr=0.001), He 초깃값, 배치 정규화, 드롭아웃 0.2, 가중치 감소 5e-7, 배치 100, 20에폭
- 데이터    : 훈련 50,000 / 검증 10,000 (분할 시드 0 고정)
- 시드       : 학습용 시드 0, 1 (compare_depth_width.py와 같음)
- 비교 기준  : 에폭별 검증 정확도 중 "가장 좋았던 에폭"의 값, 시드 평균 ± 표준편차
- 검증 데이터로만 비교하고, 시험 데이터는 쓰지 않는다

실행: C:\dev\GitHub\knu_fashion_project 폴더에서  python team_project/experiments/2_structure/compare_width_512.py
결과: 화면에 결과 표, compare_width_512.png 저장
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
WIDTH = 512
depths = [3, 4]
seeds = [0, 1]
max_epochs = 20
batch_size = 100
train_size = x_train.shape[0]
iter_per_epoch = int(max(train_size / batch_size, 1))   # 500
iters_num = max_epochs * iter_per_epoch                  # 10,000

# 비교용: compare_depth_width.py(20에폭, 시드 0·1)의 너비 256 결과, best val 평균 (%)
REF_256 = {3: 90.37, 4: 90.27}

train_acc = {d: [] for d in depths}   # 시드별 에폭마다 훈련 정확도
val_acc = {d: [] for d in depths}     # 시드별 에폭마다 검증 정확도

for seed in seeds:
    print("=========== seed", seed, "===========")
    for d in depths:
        np.random.seed(seed)   # 학습용 시드 (데이터 분할에는 영향 없음)
        network = MultiLayerNetExtend(input_size=784, hidden_size_list=[WIDTH] * d, output_size=10,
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

        train_acc[d].append(tr_list)
        val_acc[d].append(va_list)
        print("은닉층", d, "개 x 너비", WIDTH, "| best val", round(max(va_list), 4),
              "(에폭", int(np.argmax(va_list)) + 1, ") | 마지막 val", round(va_list[-1], 4), flush=True)

# ── 깊이별 요약: 시드마다 "가장 좋았던 에폭"의 검증 정확도를 구한 뒤 시드 평균 ──
best_mean, best_std, best_epoch, gap = {}, {}, {}, {}
for d in depths:
    va = np.array(val_acc[d])            # (시드, 에폭)
    tr = np.array(train_acc[d])
    best_idx = va.argmax(axis=1)         # 시드별 최고 에폭
    best_va = va.max(axis=1)
    best_tr = tr[np.arange(len(seeds)), best_idx]
    best_mean[d] = best_va.mean()
    best_std[d] = best_va.std()
    best_epoch[d] = best_idx.mean() + 1
    gap[d] = (best_tr - best_va).mean()

# ── 결과 표 ──
print("\n=========== 너비 " + str(WIDTH) + " 결과 (가장 좋았던 에폭의 val, 시드 " + str(len(seeds)) + "개 평균) ===========")
print("은닉층 | 너비 256 (참고) | 너비 " + str(WIDTH) + " 평균 ± 표준편차 | 차이 | 평균 best 에폭 | train−val 차이")
for d in depths:
    m = best_mean[d] * 100
    print(str(d).rjust(5), "|",
          format(REF_256[d], '.2f') + "%", "|",
          format(m, '.2f') + "% ± " + format(best_std[d] * 100, '.2f') + "%p", "|",
          format(m - REF_256[d], '+.2f') + "%p", "|",
          format(best_epoch[d], '.1f'), "|",
          format(gap[d] * 100, '.2f') + "%p")

# ── 그래프: 왼쪽 깊이별 너비 256 vs 512 막대, 오른쪽 너비 512의 에폭별 검증 정확도(시드 평균) ──
plt.figure(figsize=(12, 4.5))

plt.subplot(1, 2, 1)
x = np.arange(len(depths))
bar_w = 0.35
ref = [REF_256[d] for d in depths]
new = [best_mean[d] * 100 for d in depths]
new_std = [best_std[d] * 100 for d in depths]
plt.bar(x - bar_w / 2, ref, bar_w, label='width 256 (20 epochs, ref)')
plt.bar(x + bar_w / 2, new, bar_w, yerr=new_std, capsize=5, label='width ' + str(WIDTH))
for j in range(len(depths)):
    plt.text(x[j] - bar_w / 2, ref[j] + 0.03, format(ref[j], '.2f'), ha='center', va='bottom', fontsize=9)
    plt.text(x[j] + bar_w / 2, new[j] + 0.03, format(new[j], '.2f'), ha='center', va='bottom', fontsize=9)
plt.xticks(x, [str(d) + ' hidden' for d in depths])
plt.ylim(min(ref + new) - 1, max(ref + new) + 0.5)
plt.ylabel("best validation accuracy (%)")
plt.title("Width 256 vs " + str(WIDTH) + " (" + str(len(seeds)) + " seeds)")
plt.legend(loc='lower right')

plt.subplot(1, 2, 2)
epochs = np.arange(1, max_epochs + 1)
for d in depths:
    plt.plot(epochs, np.array(val_acc[d]).mean(axis=0), marker='o', markersize=3,
             label=str(d) + ' hidden x ' + str(WIDTH))
plt.xlabel("epochs")
plt.ylabel("validation accuracy (mean of seeds)")
plt.title("Validation accuracy by epoch (width " + str(WIDTH) + ")")
plt.legend(loc='lower right')

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'compare_width_512.png'), dpi=100)
plt.show()
