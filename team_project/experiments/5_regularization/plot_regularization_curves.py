# coding: utf-8
r"""
[실험 5 그래프] 드롭아웃·가중치 감소가 오버피팅을 얼마나 줄였는지 보기

compare_regularization.py가 results 폴더에 저장한 결과(JSON)를 읽어서 그래프만 그린다. 학습은 하지 않는다.
  ① 에폭별 검증 정확도      : 가중치 감소 0, 드롭아웃 0.1~0.4 (시드 평균)
  ② 에폭별 훈련−검증 차이  : 같은 조건. 차이가 벌어질수록 오버피팅이 심하다
  ③ 드롭아웃별 최고 검증 정확도 : 가중치 감소 계수마다 선 하나 (시드 평균 ± 표준편차)
  ④ 드롭아웃별 훈련−검증 차이  : ③과 같은 조건, 가장 좋았던 에폭 기준

훈련 정확도는 compare_regularization.py와 같이 훈련 데이터 앞 1만 장으로, 드롭아웃을 끈 상태(accuracy 함수)에서 잰 값이다.

실행: C:\dev\GitHub\knu_fashion_project 폴더에서
  python team_project/experiments/5_regularization/plot_regularization_curves.py
결과: regularization_curves.png 저장
"""
import os, glob, json
import numpy as np
import matplotlib.pyplot as plt

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(SAVE_DIR, 'results')

# ── 결과 읽기: (드롭아웃, 가중치 감소) → 시드별 결과 목록 ──
results = {}
for p in glob.glob(os.path.join(RESULT_DIR, '*.json')):
    with open(p) as f:
        r = json.load(f)
    results.setdefault((r['dropout'], r['weight_decay']), []).append(r)

dropout_ratios = sorted({c[0] for c in results})
weight_decays = sorted({c[1] for c in results})

def curves(c):
    rs = results[c]
    tr = np.array([r['train_acc'] for r in rs]) * 100   # (시드, 에폭)
    va = np.array([r['val_acc'] for r in rs]) * 100
    return tr, va

def best(c):
    tr, va = curves(c)
    idx = va.argmax(axis=1)                              # 시드별 가장 좋았던 에폭
    best_va = va.max(axis=1)
    gap = tr[np.arange(len(idx)), idx] - best_va
    return best_va.mean(), best_va.std(), gap.mean()

colors = plt.cm.viridis(np.linspace(0, 0.85, len(dropout_ratios)))
plt.figure(figsize=(13, 9))

# ① 에폭별 검증 정확도 (가중치 감소 0)
plt.subplot(2, 2, 1)
for k, dr in enumerate(dropout_ratios):
    tr, va = curves((dr, 0))
    plt.plot(np.arange(1, va.shape[1] + 1), va.mean(axis=0), color=colors[k], label='dropout ' + str(dr))
plt.xlabel("epochs")
plt.ylabel("validation accuracy (%)")
plt.ylim(88, 91.5)
plt.title("1. Validation accuracy by epoch (weight decay 0)")
plt.legend(loc='lower right')

# ② 에폭별 훈련−검증 차이 (가중치 감소 0)
plt.subplot(2, 2, 2)
for k, dr in enumerate(dropout_ratios):
    tr, va = curves((dr, 0))
    plt.plot(np.arange(1, va.shape[1] + 1), (tr - va).mean(axis=0), color=colors[k], label='dropout ' + str(dr))
plt.xlabel("epochs")
plt.ylabel("train - validation accuracy (%p)")
plt.title("2. Overfitting gap by epoch (weight decay 0)")
plt.legend(loc='upper left')

# ③ 드롭아웃별 최고 검증 정확도 (가중치 감소마다 선 하나)
wd_colors = plt.cm.plasma(np.linspace(0, 0.8, len(weight_decays)))
plt.subplot(2, 2, 3)
for k, wd in enumerate(weight_decays):
    stats = [best((dr, wd)) for dr in dropout_ratios]
    plt.errorbar(dropout_ratios, [s[0] for s in stats], yerr=[s[1] for s in stats],
                 marker='o', capsize=4, color=wd_colors[k], label='weight decay ' + format(wd, 'g'))
plt.xticks(dropout_ratios)
plt.xlabel("dropout ratio")
plt.ylabel("best validation accuracy (%)")
plt.title("3. Best validation accuracy (mean of seeds)")
plt.legend(loc='lower left')

# ④ 드롭아웃별 훈련−검증 차이 (가장 좋았던 에폭 기준)
plt.subplot(2, 2, 4)
for k, wd in enumerate(weight_decays):
    plt.plot(dropout_ratios, [best((dr, wd))[2] for dr in dropout_ratios],
             marker='o', color=wd_colors[k], label='weight decay ' + format(wd, 'g'))
plt.xticks(dropout_ratios)
plt.xlabel("dropout ratio")
plt.ylabel("train - validation at best epoch (%p)")
plt.title("4. Overfitting gap at best epoch")
plt.legend(loc='upper right')

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'regularization_curves.png'), dpi=100)
plt.show()
