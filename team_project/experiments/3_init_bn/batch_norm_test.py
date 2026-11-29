# coding: utf-8
# [실험 3-2] 배치 정규화 사용 vs 미사용 — 교재 ch06/batch_norm_test.py를 Fashion-MNIST로 바꾼 것
# 조건: 은닉층 100 x 5, SGD(lr=0.01), 훈련 데이터 1,000장, 배치 100, 20에폭 / 비교: 훈련 정확도
# 실행: C:\dev\GitHub\knu_fashion_project 폴더에서  python team_project/experiments/3_init_bn/batch_norm_test.py
import sys, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')   # 프로젝트 최상위 폴더 (3단계 위)
sys.path.append(ROOT)  # common, dataset 폴더를 가져올 수 있도록 추가

import numpy as np
import matplotlib.pyplot as plt
from dataset import mnist_reader   # Fashion-MNIST 읽기 (mnist.py 대신, 팀 프로젝트의 dataset/mnist_reader.py)
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.optimizer import SGD, Adam

# Fashion-MNIST 데이터 읽기==========
data_dir = os.path.join(ROOT, 'dataset', 'fashion')
x_train, t_train = mnist_reader.load_mnist(data_dir, kind='train')
x_test, t_test = mnist_reader.load_mnist(data_dir, kind='t10k')

# 픽셀 값을 0~1로 정규화 (load_mnist(normalize=True)와 같게. mnist_reader는 0~255 정수 그대로 돌려줌)
x_train = x_train / 255.0
x_test = x_test / 255.0

# 학습 데이터를 줄임
x_train = x_train[:1000]
t_train = t_train[:1000]

max_epochs = 20
train_size = x_train.shape[0]
batch_size = 100
learning_rate = 0.01


def __train(weight_init_std):
    bn_network = MultiLayerNetExtend(input_size=784, hidden_size_list=[100, 100, 100, 100, 100], output_size=10, 
                                    weight_init_std=weight_init_std, use_batchnorm=True)
    network = MultiLayerNetExtend(input_size=784, hidden_size_list=[100, 100, 100, 100, 100], output_size=10,
                                weight_init_std=weight_init_std)
    optimizer = SGD(lr=learning_rate)
    
    train_acc_list = []
    bn_train_acc_list = []
    
    iter_per_epoch = max(train_size / batch_size, 1)
    epoch_cnt = 0
    
    for i in range(1000000000):
        batch_mask = np.random.choice(train_size, batch_size)
        x_batch = x_train[batch_mask]
        t_batch = t_train[batch_mask]
    
        for _network in (bn_network, network):
            grads = _network.gradient(x_batch, t_batch)
            optimizer.update(_network.params, grads)
    
        if i % iter_per_epoch == 0:
            train_acc = network.accuracy(x_train, t_train)
            bn_train_acc = bn_network.accuracy(x_train, t_train)
            train_acc_list.append(train_acc)
            bn_train_acc_list.append(bn_train_acc)
    
            print("epoch:" + str(epoch_cnt) + " | " + str(train_acc) + " - " + str(bn_train_acc))
    
            epoch_cnt += 1
            if epoch_cnt >= max_epochs:
                break
                
    return train_acc_list, bn_train_acc_list


# 그래프 그리기==========
weight_scale_list = np.logspace(0, -4, num=16)
x = np.arange(max_epochs)

train_acc_list, bn_train_acc_list = __train(weight_scale_list[4])
    
plt.title("Training Accuracy")
plt.plot(x, bn_train_acc_list, label='Batch Normalization', markevery=2)
plt.plot(x, train_acc_list, linestyle = "--", label='Normal(without BatchNorm)', markevery=2)
plt.ylim(0, 1.0)
plt.xlim(0, max_epochs)
plt.ylabel("accuracy")
plt.xlabel("epochs")
plt.legend(loc='lower right')
    
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'batch_norm_test.png'), dpi=100)   # 그림 저장
plt.show()
