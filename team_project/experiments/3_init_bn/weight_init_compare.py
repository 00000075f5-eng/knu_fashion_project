# coding: utf-8
# [실험 3-1] 초깃값 비교 (std=0.01, Xavier, He) — 교재 ch06/weight_init_compare.py를 Fashion-MNIST로 바꾼 것
# 조건: 은닉층 100-100-100-100, Adam(lr=0.001), 배치 128, 반복 2,000번, 6만 장 전체 사용 / 비교: 훈련 손실
# 실행: C:\dev\GitHub\knu_fashion_project 폴더에서  python team_project/experiments/3_init_bn/weight_init_compare.py
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')   # 프로젝트 최상위 폴더 (3단계 위)
sys.path.append(ROOT)  # common, dataset 폴더를 가져올 수 있도록 추가
import numpy as np
import matplotlib.pyplot as plt
from dataset import mnist_reader   # Fashion-MNIST 읽기 (mnist.py 대신, 팀 프로젝트의 dataset/mnist_reader.py)
from common.util import smooth_curve
from common.multi_layer_net import MultiLayerNet
from common.optimizer import Adam


# 0. Fashion-MNIST 데이터 읽기==========
data_dir = os.path.join(ROOT, 'dataset', 'fashion')
x_train, t_train = mnist_reader.load_mnist(data_dir, kind='train')
x_test, t_test = mnist_reader.load_mnist(data_dir, kind='t10k')

# 픽셀 값을 0~1로 정규화 (load_mnist(normalize=True)와 같게. mnist_reader는 0~255 정수 그대로 돌려줌)
x_train = x_train / 255.0
x_test = x_test / 255.0

train_size = x_train.shape[0]
batch_size = 128
max_iterations = 2000


# 1. 실험용 설정==========
weight_init_types = {'std=0.01': 0.01, 'Xavier': 'sigmoid', 'He': 'relu'}
learning_rate = 0.001          # Adam 학습률 (손실이 0에 수렴하도록 조절)

networks = {}
optimizers = {}
train_loss = {}
for key, weight_type in weight_init_types.items():
    networks[key] = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100],
                                  output_size=10, weight_init_std=weight_type)
    optimizers[key] = Adam(lr=learning_rate)    # 네트워크마다 Adam을 따로 만든다
    train_loss[key] = []


# 2. 훈련 시작==========
for i in range(max_iterations):
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    for key in weight_init_types.keys():
        grads = networks[key].gradient(x_batch, t_batch)
        optimizers[key].update(networks[key].params, grads)

        loss = networks[key].loss(x_batch, t_batch)
        train_loss[key].append(loss)

    if i % 100 == 0:
        print("===========" + "iteration:" + str(i) + "===========")
        for key in weight_init_types.keys():
            loss = networks[key].loss(x_batch, t_batch)
            print(key + ":" + str(loss))


# 3. 그래프 그리기==========
markers = {'std=0.01': 'o', 'Xavier': 's', 'He': 'D'}
x = np.arange(max_iterations)
for key in weight_init_types.keys():
    plt.plot(x, smooth_curve(train_loss[key]), marker=markers[key], markevery=100, label=key)
plt.xlabel("iterations")
plt.ylabel("loss")
plt.ylim(0, 2.5)
plt.legend()
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weight_init_compare.png'), dpi=100)   # 그림 저장
plt.show()
