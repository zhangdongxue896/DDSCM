# adaptive coreset
from datetime import time

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans


def myfunc(e):
    return e[1]


def adaptive(data, m):
    data1 = data
    b = []

    # while loop
    while data1.shape[0] > 20:
        samples = np.random.choice(data1.shape[0], 20, replace=False)
        s = data1.iloc[samples]
        dist = []
        # removing half points
        for i in range(len(data1)):
            dist.append(min(np.linalg.norm(s - data1.iloc[i], axis=1)))
        for ind, val in enumerate(dist):
            dist[ind] = (ind, val)
        dist.sort(key=myfunc)
        data2 = []
        for i in range(int(len(dist) / 2), len(dist)):
            data2.append(data1.iloc[dist[i][0]])
        data1 = pd.DataFrame(data2)
        b.extend(np.array(s))

    min_dist = []
    b = pd.DataFrame(data=b, columns=data.columns)
    for i in range(len(data)):
        min_dist.append(min(np.linalg.norm(b - data.iloc[i], axis=1) ** 2))
    suma = sum(min_dist)
    ma = []
    for i in range(len(data)):
        ma.append(min_dist[i] / suma)
    pr = []
    suma = sum(ma)
    for i in range(len(data)):
        pr.append(ma[i] / suma)
    sample = np.random.choice(data.shape[0], m, replace=False, p=pr)
    c = data.iloc[sample]
    weights = []
    for sam in sample:
        weights.append(1 / (pr[sam] * m))

    return c

if __name__ == "__main__":
    data = pd.read_csv('../data/original/idData/urbanGB-36w.csv', header=None)
    X1 = data.iloc[:, 1:-1].values
    coreset, weights = adaptive(data, 5000)

    X2 = coreset.iloc[:, 1:-1].values
    plt.figure(figsize=(12, 6))
    # 原始数据集用灰色点表示
    plt.scatter(X1[:, 0], X1[:, 1], color='gray', marker='o', label='Original Data')

    # 核心样本用蓝色点表示
    plt.scatter(X2[:, 0], X2[:, 1], color='blue', marker='o', label='Coreset')

    # 显示图例和标题
    plt.legend()
    plt.title('Scatter Plot of Original Data and Coreset')
    plt.show()
# if __name__ =="__main__":
#     new = np.random.choice(y.shape[0], 10000, replace=False)
#     y_new = y.iloc[new]
#     centers = [100, 200]
#     subset_le = [1000, 2000, 3000, 4000, 5000]
#     cost_adaptive = {}
#
#     for center in centers:
#         for lenth in subset_le:
#             t0 = time.time()
#             y_coreset, y_weights = adaptive(y_new, lenth)
#             y_weights = [int(y.shape[0]) * x for x in y_weights]
#             y_weights = [x / int(y_new.shape[0]) for x in y_weights]
#
#             kmeans = KMeans(n_clusters=center, init='k-means++', max_iter=5, n_init=1).fit(y_coreset,
#                                                                                            sample_weight=y_weights)
#             t1 = time.time() - t0
#
#             cost_adaptive[(center, lenth)] = [kmeans.inertia_, t1]
#
#     print(cost_adaptive)
