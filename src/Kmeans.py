import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn import datasets
from sklearn.metrics import adjusted_rand_score
from Evaluate import get_RI

data = pd.read_csv('../data/original/idData/4k.csv', header=None)
X = data.iloc[:, 1:-1].values
input_data=data.iloc[:, :-1].values
estimator = KMeans(n_clusters=5)
estimator.fit(X)
label_pred = estimator.labels_

well_samples = pd.read_csv('results/4k_well_samples.csv', header=None)
X2 = well_samples.iloc[:, 1:].values
# 获取samples数据点与data中数据点第一列相同的点对应的最后一列数据
samples_true = []
for i in range(len(well_samples)):
    for j in range(len(input_data)):
        if well_samples.iloc[i, 0] == input_data[j, 0]:
            samples_true.append(label_pred[j])
            break
print(len(samples_true))
estimator = KMeans(n_clusters=5)
estimator.fit(X2)
sampleslabel_pred = estimator.labels_
samples_ARI = adjusted_rand_score(samples_true, sampleslabel_pred)
print('samples_ari',samples_ARI)
samples_RI = get_RI(samples_true, sampleslabel_pred)
print('samples_RI:',samples_RI)


#画图
fig, axs = plt.subplots(1, 2, figsize=(12, 6))

# Plotting the first subplot
axs[0].scatter(X[:, 0], X[:, 1], c=label_pred, marker='.')
axs[0].set_title('original')

# Plotting the second subplot
axs[1].scatter(X2[:, 0], X2[:, 1], c=sampleslabel_pred, marker='.')
axs[1].set_title('samples')

plt.show()