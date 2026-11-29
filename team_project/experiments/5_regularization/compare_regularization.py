# coding: utf-8
r"""
[실험 5] 오버피팅 방지: 드롭아웃 비율 × 가중치 감소 계수 전체 그리드

강의 6.4절 오버피팅 방지 기법(가중치 감소, 드롭아웃)을 최종 조건에서 비교한다.
일부러 40에폭까지 길게 학습해 오버피팅이 드러나게 하고, 규제가 그 차이를 얼마나 줄이는지 본다.

- 바꾸는 것 : 드롭아웃 비율 {0.1, 0.2, 0.3, 0.4} × 가중치 감소 계수 {0, 1e-5, 1e-4, 1e-3} = 16가지
               (지난 탐색에서 1e-8~1e-5는 효과가 거의 없었으므로 더 큰 값까지 본다)
- 고정하는 것: 구조 784 → 256 → 256 → 256 → 10, Adam lr 0.001 (최종 모델과 같음),
               He 초깃값, 배치 정규화, 배치 100, 40에폭
- 데이터    : 훈련 50,000 / 검증 10,000 (분할 시드 0 고정)
- 시드       : 학습용 시드 0, 1
- 비교 기준  : 1순위 "가장 좋았던 에폭"의 검증 정확도 (시드 평균 ± 표준편차)
               2순위 그 에폭에서의 훈련−검증 차이 (오버피팅 정도)
- 검증 데이터로만 비교하고, 시험 데이터는 쓰지 않는다

시간 기록
- 학습 한 번이 끝날 때마다 걸린 시간, 누적 시간, 남은 예상 시간을 출력한다.
- 마지막에 전체 걸린 시간을 출력한다.

중간 저장 (오래 걸리므로)
- 학습 한 번이 끝날 때마다 결과를 results 폴더에 파일 하나로 저장한다.
- 중간에 멈춰도 다시 실행하면 이미 끝난 학습은 건너뛰고 이어서 한다.

실행: C:\dev\GitHub\knu_fashion_project 폴더에서
  python team_project/experiments/5_regularization/compare_regularization.py        (시드 0, 1 모두)
  python team_project/experiments/5_regularization/compare_regularization.py 0      (시드 0만)
  python team_project/experiments/5_regularization/compare_regularization.py 1      (시드 1만)
  → 터미널 2개에서 0과 1을 따로 동시에 돌리면 시간을 줄일 수 있다.
    둘 다 끝난 뒤 인자 없이 한 번 더 실행하면 (학습은 모두 건너뛰고) 결과 표와 그림만 만든다.
결과: 화면에 결과 표, compare_regularization.png 저장
"""
import sys, os, time, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, os.pardir)
sys.path.append(ROOT)  # 프로젝트 최상위 폴더(3단계 위)를 경로에 추가 (common, dataset을 가져오기 위해)
import numpy as np
import matplotlib.pyplot as plt
from dataset.fashion_mnist import load_fashion_mnist
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.optimizer import Adam
from common.util import shuffle_dataset

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(SAVE_DIR, 'results')
os.makedirs(RESULT_DIR, exist_ok=True)

def fmt_time(sec):
    sec = int(sec)
    return "%d:%02d:%02d" % (sec // 3600, sec % 3600 // 60, sec % 60)

# ── 데이터: 최종 모델과 똑같이 훈련 50,000 / 검증 10,000으로 나눈다 (분할 시드 0 고정) ──
np.random.seed(0)
(x_train, t_train), (x_test, t_test) = load_fashion_mnist(normalize=True, one_hot_label=True)
x_train, t_train = shuffle_dataset(x_train, t_train)
validation_num = 10000
x_val, t_val = x_train[:validation_num], t_train[:validation_num]
x_train, t_train = x_train[validation_num:], t_train[validation_num:]

# ── 실험 설정 ──
dropout_ratios = [0.1, 0.2, 0.3, 0.4]
weight_decays = [0, 1e-5, 1e-4, 1e-3]
all_seeds = [0, 1]
seeds_to_run = [int(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else all_seeds
hidden_size_list = [256, 256, 256]
learning_rate = 0.001
max_epochs = 40
batch_size = 100
train_size = x_train.shape[0]
iter_per_epoch = int(max(train_size / batch_size, 1))   # 500
iters_num = max_epochs * iter_per_epoch                  # 40에폭 = 20,000

combos = [(dr, wd) for dr in dropout_ratios for wd in weight_decays]   # 16가지

def result_path(dr, wd, seed):
    return os.path.join(RESULT_DIR, "dropout%.1f_wd%g_seed%d.json" % (dr, wd, seed))

# ── 학습 ──
jobs = [(seed, dr, wd) for seed in seeds_to_run for (dr, wd) in combos]
todo = [j for j in jobs if not os.path.exists(result_path(j[1], j[2], j[0]))]
print("전체", len(jobs), "회 중 이미 끝난 것", len(jobs) - len(todo), "회 → 이번에 학습할 것", len(todo), "회")

start_all = time.time()
for n, (seed, dr, wd) in enumerate(todo, 1):
    start = time.time()
    np.random.seed(seed)   # 학습용 시드 (데이터 분할에는 영향 없음)
    network = MultiLayerNetExtend(input_size=784, hidden_size_list=hidden_size_list, output_size=10,
                                  activation='relu', weight_init_std='he',
                                  weight_decay_lambda=wd,
                                  use_dropout=True, dropout_ration=dr, use_batchnorm=True)
    optimizer = Adam(lr=learning_rate)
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

    elapsed = time.time() - start
    with open(result_path(dr, wd, seed), 'w') as f:   # 중간 저장
        json.dump({'seed': seed, 'dropout': dr, 'weight_decay': wd,
                   'train_acc': tr_list, 'val_acc': va_list, 'seconds': elapsed}, f)

    total = time.time() - start_all
    remain = total / n * (len(todo) - n)
    print("[%d/%d] seed %d | dropout %.1f, wd %g | best val %.4f (에폭 %d) | 걸린 시간 %s | 누적 %s | 남은 예상 %s"
          % (n, len(todo), seed, dr, wd, max(va_list), int(np.argmax(va_list)) + 1,
             fmt_time(elapsed), fmt_time(total), fmt_time(remain)), flush=True)

if todo:
    print("\n이번 실행 학습 시간:", fmt_time(time.time() - start_all))

# ── 결과 모으기 (모든 시드의 파일을 읽는다) ──
results = {}
missing = 0
for (dr, wd) in combos:
    for seed in all_seeds:
        p = result_path(dr, wd, seed)
        if os.path.exists(p):
            with open(p) as f:
                results.setdefault((dr, wd), []).append(json.load(f))
        else:
            missing += 1
if missing:
    print("\n[알림] 아직 끝나지 않은 학습이", missing, "회 있습니다. 끝난 것만으로 표와 그림을 만듭니다.")
if not results:
    sys.exit()

total_seconds = sum(r['seconds'] for rs in results.values() for r in rs)
print("저장된 학습", sum(len(rs) for rs in results.values()), "회의 학습 시간 합계:", fmt_time(total_seconds),
      "(1회 평균", fmt_time(total_seconds / sum(len(rs) for rs in results.values())) + ")")

# ── 조합별 요약: 시드마다 "가장 좋았던 에폭"의 검증 정확도를 구한 뒤 시드 평균 ──
best_mean, best_std, best_epoch, gap = {}, {}, {}, {}
for c, rs in results.items():
    va = np.array([r['val_acc'] for r in rs])      # (시드, 에폭)
    tr = np.array([r['train_acc'] for r in rs])
    best_idx = va.argmax(axis=1)                   # 시드별 최고 에폭
    best_va = va.max(axis=1)
    best_tr = tr[np.arange(len(rs)), best_idx]
    best_mean[c] = best_va.mean()
    best_std[c] = best_va.std()
    best_epoch[c] = best_idx.mean() + 1
    gap[c] = (best_tr - best_va).mean()

# ── 결과 표 (검증 정확도 높은 순) ──
print("\n=========== 드롭아웃 × 가중치 감소 결과 (가장 좋았던 에폭의 val, 시드 평균) ===========")
print("dropout | weight decay | 시드 수 | best val 평균 ± 표준편차 | 평균 best 에폭 | train−val 차이")
for c in sorted(results, key=lambda k: -best_mean[k]):
    print(format(c[0], '.1f').rjust(7), "|", format(c[1], 'g').rjust(12), "|", str(len(results[c])).rjust(6), "|",
          format(best_mean[c] * 100, '.2f') + "% ± " + format(best_std[c] * 100, '.2f') + "%p", "|",
          format(best_epoch[c], '.1f'), "|",
          format(gap[c] * 100, '.2f') + "%p")
best_c = max(results, key=lambda k: best_mean[k])
print("\n검증 기준 최고 조합: dropout", best_c[0], ", weight decay", best_c[1],
      "(" + format(best_mean[best_c] * 100, '.2f') + "%)")

# ── 그래프: 왼쪽 best val 히트맵, 오른쪽 훈련−검증 차이 히트맵 ──
def grid_of(d):
    return np.array([[d.get((dr, wd), np.nan) for wd in weight_decays] for dr in dropout_ratios]) * 100

plt.figure(figsize=(12, 4.5))
for k, (data, title, cmap, label) in enumerate([
        (grid_of(best_mean), "Best val accuracy (%)", 'viridis', 'best val acc (%)'),
        (grid_of(gap), "Train - val gap at best epoch (%p)", 'magma_r', 'gap (%p)')]):
    plt.subplot(1, 2, k + 1)
    plt.imshow(data, cmap=cmap, aspect='auto')
    plt.colorbar(label=label)
    plt.xticks(range(len(weight_decays)), [format(w, 'g') for w in weight_decays])
    plt.yticks(range(len(dropout_ratios)), dropout_ratios)
    plt.xlabel("weight decay")
    plt.ylabel("dropout ratio")
    lo, hi = np.nanmin(data), np.nanmax(data)
    for i in range(len(dropout_ratios)):
        for j in range(len(weight_decays)):
            if not np.isnan(data[i, j]):
                level = (data[i, j] - lo) / (hi - lo) if hi > lo else 0.5   # 0~1: 칸 색이 얼마나 밝은지
                light = level > 0.6 if cmap == 'viridis' else level < 0.4    # 밝은 칸에는 검은 글씨
                plt.text(j, i, format(data[i, j], '.2f'), ha='center', va='center',
                         color='k' if light else 'w', fontsize=9)
    plt.title(title + " (" + str(max_epochs) + " epochs)")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'compare_regularization.png'), dpi=100)
plt.show()
