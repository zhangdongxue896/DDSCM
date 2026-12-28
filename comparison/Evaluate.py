import numpy as np
from sklearn.metrics import adjusted_rand_score


def PCA_DimRed(dataMat, topNfeat):  # PCA_DimRed--PCA dimension reduction,PCA降维
    meanVals = np.mean(dataMat, axis=0)
    meanRemoved = dataMat - meanVals  # 标准化（去均值）
    covMat = np.cov(meanRemoved, rowvar=False)
    eigVals, eigVets = np.linalg.eig(np.mat(covMat))  # 计算矩阵的特征值和特征向量
    eigValInd = np.argsort(eigVals)  # 将特征值从小到大排序，返回的是特征值对应的数组里的下标
    eigValInd = eigValInd[:-(topNfeat + 1):-1]  # 保留最大的前K个特征值
    redEigVects = eigVets[:, eigValInd]  # 对应的特征向量
    lowDDatMat = meanRemoved * redEigVects  # 将数据转换到低维新空间
    # reconMat = (lowDDatMat * redEigVects.T) + meanVals  # 还原原始数据
    return lowDDatMat

def calculate_hit_rates(sample_labels, original_labels, sample_indices):

    original_label_to_indices = {}
    for index, label in enumerate(original_labels):
        if label not in original_label_to_indices:
            original_label_to_indices[label] = []
        original_label_to_indices[label].append(index)
    # print(original_label_to_indices)

    # 创建一个字典来存储每个采样标签及其对应的采样位置索引，从1开始计数
    sample_label_to_indices = {}
    for label, index in zip(sample_labels, sample_indices):  # 减1是因为sample_indices是从1开始的
        if label not in sample_label_to_indices:
            sample_label_to_indices[label] = []
        sample_label_to_indices[label].append(index-1)
    # print(sample_label_to_indices)

    # 存储每个原始标签的命中率和错分率
    hit_rates = []
    miss_rates = []  # 新增一个列表来存储错分次数
    # 计算命中数和错分数
    for original_label, original_indices in original_label_to_indices.items():
        hit_count = 0  # 命中数
        miss_count = 0  # 错分数计数

        # 遍历采样数据中的每个标签及其索引集合
        for sample_label, sample_indices in sample_label_to_indices.items():
            # 检查当前采样标签的索引集合是否是原始标签索引集合的子集
            if set(sample_indices).issubset(set(original_indices)):
                # 如果是子集，则增加命中数
                hit_count += len(sample_indices)
            else:
                # 如果不是子集，检查是否有原始标签的索引被错误分配
                for index in sample_indices:
                    if index in original_indices:
                        # 如果找到错误的分配，则增加错分数计数
                        miss_count += 1

        # 计算命中率和错分率
        total_count = len(original_indices)
        if total_count > 0:
            hit_rate = hit_count / total_count
            miss_rate = miss_count / total_count
        else:
            hit_rate = 0
            miss_rate = 0

        # 将每个标签的命中率和错分率添加到列表中
        hit_rates.append(hit_rate)
        miss_rates.append(miss_rate)  # 将错分次数添加到miss_counts列表

    # print(hit_rates)
    # print(miss_rates)
    # 计算平均命中率和平均错分率，保留3位小数
    avg_hit = round(np.mean(hit_rates), 5)
    avg_miss = round(np.mean(miss_rates), 5)

    return avg_hit, avg_miss



def ARI(labels_true, labels_pred, beta=1.):
    ari = adjusted_rand_score(labels_true, labels_pred)
    return ari


# def RI(Gt,Y_pred):
#     a = 0
#     b = 0
#     n = len(Gt)
#     for i in range(n):
#         for j in range(n):
#             if Y_pred[i] == Y_pred[j] and Gt[i] == Gt[j]:
#                 a += 1
#             elif Y_pred[i] != Y_pred[j] and Gt[i] != Gt[j]:
#                 b += 1
#     return (a + b) * 2 / (n * (n - 1))

# def RI(Y_pred, Gt):
#     a = 0
#     b = 0
#     n = len(Gt)
#     for i in range(n):
#         for j in range(n):
#             if Y_pred[i] == Y_pred[j] and Gt[i] == Gt[j]:
#                 a += 1
#             elif Y_pred[i] != Y_pred[j] and Gt[i] != Gt[j]:
#                 b += 1
#     return (a + b) / (n * (n - 1))

from itertools import combinations

def get_RI(true_labels, pred_labels):
    """
    Calculate the Rand Index (RI) for comparing two clustering results.

    Parameters:
    true_labels (list): True cluster labels
    pred_labels (list): Predicted cluster labels

    Returns:
    float: Rand Index value
    """
    n = len(true_labels)
    a, b = 0, 0

    for (i, j) in combinations(range(n), 2):
        if (true_labels[i] == true_labels[j]) and (pred_labels[i] == pred_labels[j]):
            a += 1
        if (true_labels[i] != true_labels[j]) and (pred_labels[i] != pred_labels[j]):
            b += 1

    # Calculate Rand Index
    ri = (a + b) / (n * (n - 1) / 2)

    return ri



def calculate_average_class_rate(original_labels, sample_indices):
    # 获取唯一类别
    unique_labels = np.unique(original_labels)

    # 计算每个类别的计数
    class_counts = {label: np.sum(original_labels == label) for label in unique_labels}
    # 计算采样数据在每个类中的数量
    sampled_class_counts = {label: 0 for label in class_counts}
    for index in sample_indices:
        sampled_class_counts[original_labels[index-1]] += 1

    # 计算每个类的命中率，分母为类中的数据点数量，分子为采样数据在该类中的计数
    hit_rates = {label: sampled_count / class_counts[label] if class_counts[label] > 0 else 0 for label, sampled_count in sampled_class_counts.items()}

    # 计算平均命中率
    average_hit_rate = sum(hit_rates.values()) / len(hit_rates)

    return average_hit_rate

# Example usage
# true_labels = [ 0, 0, 0, 1, 1, 1 ]
# pred_labels = [ 0, 0, 1, 1, 1, 1 ]
#
# ri_value = rand_index(true_labels, pred_labels)
# print("Rand Index (RI):", ri_value)
