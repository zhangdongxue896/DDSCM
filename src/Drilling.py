import math
from collections import defaultdict

import pandas as pd
import numpy as np
import os
import csv
import copy

from matplotlib import pyplot as plt
from scipy.stats import stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from Boundary_Detection import mark_boundary_objects, getDistanceMatrix, select_dc, calculate_rho, calculate_deltas
from Evaluate import get_RI, calculate_hit_rates


def returnDk(matrix, k):
    """
	:param matrix: 距离矩阵
	:param k: 第k最近
	:return: 第k最近距离集合
	"""
    Dk = []
    for i in range(len(matrix)):
        Dk.append(matrix[i][k])
    return Dk


# 第k最近距的平均即eps
def returnDkAverage(Dk):
    """
	:param Dk: k-最近距离集合
	:return: Dk的平均值
	"""
    sum = 0
    for i in range(len(Dk)):
        sum = sum + Dk[i]
    return sum / len(Dk)
#确定保留井中保留哪些点

def density_bias_sampling(data, a,previous_well_samples):
    dists2 = getDistanceMatrix(data[:, 1:])
    u = np.mean(data[:, 1:], axis=0)
    threshold = np.mean(dists2) + 2 * np.std(dists2)
    # dists2 = getDistanceMatrix(filtered_data[:, 1:])
    dc = select_dc(dists2)
    # densities = calculate_rho(dists2, dc, "gasstion")
    densities = calculate_rho(dists2, dc)
    print('densities:',len(densities))

    b1 = 0.5
    b = b1 * len(data)

    # 计算 f*(x) = nk * f'(x)
    # k = np.sum(densities**a)
    # print('k',k)
    # f_star = densities**a * len(filtered_data) / k
    q = np.linalg.norm(data[:, 1:] - u, axis=1) ** 2
    # 计算每个数据点被包含在样本中的概率
    densities = densities.astype(float)
    densities[densities == 0] = 1e-12
    probabilities = b * (densities ** a) / len(data)
    normalized_probabilities = probabilities / np.sum(probabilities, axis=None, keepdims=True)  # 使用axis=None确保总和不为零
    # 进行概率抽样
    samples_indices = np.random.choice(len(data), size=int(b), replace=False, p=normalized_probabilities)
    new_samples = data[samples_indices]

    #井内数据的边界点采样，根据数据量确定近邻数量
    N = len(data)
    k1 = 0.9
    K = int(k1 * math.sqrt(N))
    print('K:', K)

    tmp_matrix = copy.deepcopy(dists2)
    for i in range(len(data)):
        tmp_matrix[i].sort()
    Dk = returnDk(tmp_matrix, K)
    eps = returnDkAverage(Dk)

    avg =np.mean(dists2)
    print('avg:',np.mean(dists2))
    print('eps-------',eps)

    # K由当前数据的数量决定
    boundary, internal = mark_boundary_objects(data, K, densities)
    # print('boundary:',boundary)
    if previous_well_samples is None:
        print('previous_well_samples is None')
        well_samples = np.concatenate((new_samples, boundary))
    # 将新采样和边界数据添加到 previous_well_samples
    else:
        print('previous_well_samples is not None')
        well_samples = np.concatenate((previous_well_samples, new_samples, boundary))
    # 确保 well_samples 中没有重复
    well_samples = np.unique(well_samples, axis=0)
    print('井内采样数目:', len(well_samples))
    return well_samples,eps,threshold,boundary,K,avg


previous_well_index = []  # Store all previously visited well_index

max_iterations = 5
def adjust_interval(unvisited, boundary, threshold, K, eps, initial_interval, dmax, nums_well,count=0):
    global previous_well_index
    well_index = []  # Store the indices of unvisited points that meet the conditions
    # for x_idx, x_point in enumerate(boundary):
    #     found = False
    #     B_point_position = x_point[0]
    #     left_bound = max(0, B_point_position - initial_interval - K)
    #     right_bound = min(len(unvisited), B_point_position + initial_interval + K)
    #
    #     # 从左侧开始搜索
    #     for idx in range(int(left_bound), min(int(B_point_position), int(left_bound) + K + 1)):  # 将K改为K+1，确保不会越界
    #         if idx < len(unvisited):  # 在访问unvisited之前检查索引是否有效
    #             u_point_position = unvisited[idx][0]
    #             if u_point_position >= 0 and u_point_position < len(
    #                     unvisited) and u_point_position not in well_index and u_point_position not in previous_well_index:
    #                 distance = np.linalg.norm(x_point[1:] - unvisited[idx][1:])
    #                 if math.isclose(distance, 2*eps, rel_tol=0):
    #                     well_index.append(u_point_position)
    #                     found = True
    #                     unvisited.pop(idx)
    #                     break  # 找到后跳出左侧循环
    #
    #     # 从右侧开始搜索
    #     for idx in range(max(int(B_point_position) + 1, int(right_bound) - K), int(right_bound) + 1):  # 同样确保不会越界
    #         if idx < len(unvisited):  # 在访问unvisited之前检查索引是否有效
    #             u_point_position = unvisited[idx][0]
    #             if u_point_position >= 0 and u_point_position < len(
    #                     unvisited) and u_point_position not in well_index and u_point_position not in previous_well_index:
    #                 distance = np.linalg.norm(x_point[1:] - unvisited[idx][1:])
    #                 if math.isclose(distance, 2*eps, rel_tol=0):
    #                     well_index.append(u_point_position)
    #                     found = True
    #                     unvisited.pop(idx)
    #                     break  # 找到后跳出右侧循环
    max_distance_points = []  # Store the indices of points with the largest distance
    max_distance = 0  # Initialize the maximum distance
    for x_idx, x_point in enumerate(boundary):
        found = False
        B_point_position = x_point[0]
        left_bound = max(0, B_point_position - initial_interval - K)
        right_bound = min(len(unvisited), B_point_position + initial_interval + K)

        # 从左侧开始搜索
        for idx in range(int(left_bound), min(int(B_point_position), int(left_bound) + K + 1)):
            if idx < len(unvisited):
                u_point_position = unvisited[idx][0]
                if u_point_position >= 0 and u_point_position < len(unvisited) and u_point_position not in well_index and u_point_position not in previous_well_index:
                    distance = np.linalg.norm(x_point[1:] - unvisited[idx][1:])
                    if math.isclose(distance, 2*eps, rel_tol=eps):
                        well_index.append(u_point_position)
                        max_distance_points.append((u_point_position, distance))
                        if len(max_distance_points) > nums_well:
                            max_distance_points.sort(key=lambda x: x[1], reverse=True)
                            well_index = [p[0] for p in max_distance_points[:nums_well]]
                            max_distance_points = max_distance_points[:nums_well]
                            break  # 找到前num_wells个最大距离点后跳出左侧循环

        # 从右侧开始搜索
        for idx in range(max(int(B_point_position) + 1, int(right_bound) - K), int(right_bound) + 1):
            if idx < len(unvisited):
                u_point_position = unvisited[idx][0]
                if u_point_position >= 0 and u_point_position < len(unvisited) and u_point_position not in well_index and u_point_position not in previous_well_index:
                    distance = np.linalg.norm(x_point[1:] - unvisited[idx][1:])
                    if math.isclose(distance, 2*eps, rel_tol=eps):
                        well_index.append(u_point_position)
                        max_distance_points.append((u_point_position, distance))
                        if len(max_distance_points) > nums_well:
                            max_distance_points.sort(key=lambda x: x[1], reverse=True)
                            well_index = [p[0] for p in max_distance_points[:nums_well]]
                            max_distance_points = max_distance_points[:nums_well]
                            break  # 找到前num_wells个最大距离点后跳出右侧循环
        # if not found:
        #     count += 1
        #     if count>max_iterations or len(unvisited) <= 0:  # Exit the loop if max iterations reached
        #         # print('Maximum iterations reached. Unable to find corresponding point for', x_point)
        #         # d += avg
        #         continue
        #     else:
        #         interval = initial_interval + K
        #         # eps += eps
        #         print('****************************循环')
        #         return adjust_interval(unvisited, boundary, threshold, K, eps, interval, dmax, nums_well,count)
    previous_well_index.append(well_index.copy())
    print('well_index:', well_index)
    # print('p_well_index:', previous_well_index)
    return well_index



#根据K个邻居和已采样点的局部密度调整井大小
# def adjust_wellsize(k):
# writer = pd.ExcelWriter('8k_avg.xlsx')
def well_sampling(data, initial_interval, initial_well_size, num_wells,dmax,max_samples):
    global well_samples, well_index, well_id
    sampled_data = []
    output_path='./Drill/'
    #第一波井
    for well_id in range(1, num_wells + 1):
        # start_index = np.random.randint(1, len(data) - initial_well_size * initial_interval)
        well_data = []
        start_index = np.random.randint(0, len(data) - initial_well_size)  # 修改这里，从0开始
        if start_index + initial_well_size > len(data):
            start_index = len(data) - initial_well_size  # 如果超出，取到列表末尾
        for j in range(start_index, start_index + initial_well_size):
            if j + initial_well_size > len(data):
                break
            well_data.append(data[j - 1].tolist())
        sampled_data.extend(well_data)
        well_df = pd.DataFrame(well_data)
        well_df.to_csv(output_path+'Drill' + str(well_id) + '.csv', header=None, index=False)
    proarray = np.array(sampled_data)
    well_samples, eps, threshold, boundary,K,avg = density_bias_sampling(proarray, -1,previous_well_samples=None)
    print('*********well_id',well_id)


    #如果点没有被采完，就继续打井
    #接下来几波井
    #通过d(自适应停止准则），d如何去考虑最后增加到某个阈值边界点判断就不再扩展新的类
    d = 0
    loop_data = []
    # eps = eps + avg
    while len(well_samples) < max_samples:
    # while len(well_samples) < max_samples and d < dmax:
    # while d < dmax:
        print('------------继续打井---------')
        data_indices = [row[0] for row in data]
        sampled_indices = [row[0] for row in sampled_data]

        # 创建一个空的哈希表（默认dict）来存储已访问的数据点索引
        visited = defaultdict(set)

        # 遍历sampled_data，将每个数据点的索引添加到哈希表中
        for s in sampled_indices:
            visited[s].add(s)

        # 初始化未访问的数据点列表
        unvisited = [d.tolist() for d in data if d[0] not in visited[d[0]]]
        print('已经访问：',len(sampled_data))

        # 连续打井2次没有新的井Index，增大d更大
        print('eps:', eps)
        well_index = adjust_interval(unvisited, boundary, threshold, K, eps, initial_interval, dmax,num_wells)
        new_add = []
        if well_index !=[]:
            for idx in well_index:
                well_data = []
                well_id += 1
                initial_well_size = K
                for j in range(int(idx), int(idx) + initial_well_size):
                    if j+initial_well_size >= len(unvisited):
                        break
                    if unvisited[j - 1] not in sampled_data:
                        well_data.append(unvisited[j - 1])
                        sampled_data.append(unvisited[j - 1])

                new_add.extend(well_data)
                # print('新添加数目：', len(new_add))
            if len(new_add) == 0:  # 如果没有新数据，退出循环
                break
            else:
                proarray = np.concatenate((well_samples, new_add), axis=0)
                well_samples, eps, threshold, boundary,K,avg = density_bias_sampling(proarray, -1,well_samples)
                print('well_samples:', len(well_samples))
                print('执行well_samples')
        else:
            # new_eps +=avg
            # well_index = adjust_interval(unvisited, boundary, threshold, K, new_eps, initial_interval,avg,dmax)
            print("重新随机打井**********************")
            well_id = well_id + num_wells
            print('well_id',well_id)
            # # 计算还需要打多少个井来达到目标数量
            # remaining_samples = max_samples - len(well_samples)
            # if remaining_samples <= initial_well_size:
            #     # 如果剩余样本数小于等于当前井大小，直接使用剩余样本数作为新的井大小
            #     new_initial_well_size = remaining_samples
            # else:
            #     # 否则，根据剩余样本数和当前井大小的比例调整
            #     new_initial_well_size = int(remaining_samples / (num_wells - well_id + 1))
            # 更新初始井大小并打井
            # initial_well_size = new_initial_well_size
            initial_interval = K
            initial_well_size = K
            for well_id in range(1, num_wells + 1):
                start_index = np.random.randint(1, len(unvisited) - initial_well_size * initial_interval)
                well_data = []
                for j in range(start_index, start_index + initial_well_size):
                    if j + initial_well_size > len(unvisited):
                        break
                    well_data.append(unvisited[j - 1])
                sampled_data.extend(well_data)
                well_df = pd.DataFrame(well_data)
                well_df.to_csv(output_path + 'Drill' + str(well_id) + '.csv', header=None, index=False)
            proarray = np.array(sampled_data)
            well_samples, eps, threshold, boundary, K,avg = density_bias_sampling(proarray, -1, well_samples)
            eps +=eps
        sampled_indices = [row[0] for row in sampled_data]

        # 创建一个空的哈希表（默认dict）来存储已访问的数据点索引
        visited = defaultdict(set)

        # 遍历sampled_data，将每个数据点的索引添加到哈希表中
        for s in sampled_indices:
            visited[s].add(s)

        # 初始化未访问的数据点列表
        unvisited = [d.tolist() for d in data if d[0] not in visited[d[0]]]
        print('已经访问2：',len(sampled_data))
        print('len(unvisited)', len(unvisited))
        well_df = pd.DataFrame(well_samples)
        well_df.to_csv(output_path+'well_samples' + str(well_id) + '.csv', header=None, index=False)
        if len(well_samples) >= max_samples:
            break  # Break the loop if conditions are met
    print('井的数量', well_id)
    return sampled_data,well_samples

if __name__ == "__main__":
    data = pd.read_csv('../data/original/idData/4k.csv', header=None)
    input_data=data.iloc[:, :-1].values
    # print('input_data:',input_data)
    N = len(data)
    k1 = 0.3
    initial_well_size = int(k1 * math.sqrt(N))
    print('ini',initial_well_size)
    #最终采样和初始井大小也有关系
    sampled_data, well_samples = well_sampling(input_data, 100, initial_well_size, 10, 5,500)
    X = data.iloc[:, 1:-1].values
    estimator = KMeans(n_clusters=2)
    estimator.fit(X)
    label_pred = estimator.labels_

    well_samples = pd.DataFrame(well_samples)
    X2 = well_samples.iloc[:, 1:].values
    estimator = KMeans(n_clusters=2)
    estimator.fit(X2)
    sampleslabel_pred = estimator.labels_

    coreset_hash = {data.iloc[i, 0]: i for i in range(len(data))}  # 使用data的第一列创建字典，而不是coreset
    samples_true = []
    sampling_positions = []
    for j, data_val in enumerate(well_samples.iloc[:, 0]):  # 使用coreset的第一列
        if data_val in coreset_hash:  # 检查data_val是否在data中
            samples_true.append(label_pred[coreset_hash[data_val]])
            sampling_positions.append(int(data_val))
    samples_RI = get_RI(samples_true, sampleslabel_pred)
    samples_ARI = adjusted_rand_score(samples_true, sampleslabel_pred)
    hit_rates, mis_rate = calculate_hit_rates(sampleslabel_pred, label_pred, sampling_positions)
    print(samples_RI)
    # # 画图并保存
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))

    axs[0].scatter(X[:, 0], X[:, 1], c=label_pred, marker='.')
    axs[0].set_title('Original')

    axs[1].scatter(X2[:, 0], X2[:, 1], c=sampleslabel_pred, marker='.')
    axs[1].set_title('Sampling')

    plt.show()


#
#     # 初始化变量
#     dmax_values = []
#     avg_RI_values = []
#     max_avg_RI = 0
#     max_avg_RI_dmax = 0
#     max_avg_RI_well_samples_length = 0
#
#     results = pd.DataFrame(columns=['dmax', 'avg_RI', 'data_reduction_rate'])
#
#     for dmax in range(1, 21):
#         avg_RI = 0
#         data_reduction_rate = 0
#         avg_RI = 0
#         for _ in range(10):  # 运行 10 次 K-Means
#             sampled_data, well_samples = well_sampling(input_data, 100, initial_well_size, 10, dmax)
#
#             X = data.iloc[:, 1:-1].values
#             estimator = KMeans(n_clusters=5)
#             estimator.fit(X)
#             label_pred = estimator.labels_
#
#             well_samples = pd.DataFrame(well_samples)
#             X2 = well_samples.iloc[:, 1:].values
#             estimator = KMeans(n_clusters=5)
#             estimator.fit(X2)
#             sampleslabel_pred = estimator.labels_
#
#             coreset_hash = {data.iloc[i, 0]: i for i in range(len(data))}  # 使用data的第一列创建字典，而不是coreset
#             samples_true = []
#             sampling_positions = []
#             for j, data_val in enumerate(well_samples.iloc[:, 0]):  # 使用coreset的第一列
#                 if data_val in coreset_hash:  # 检查data_val是否在data中
#                     samples_true.append(label_pred[coreset_hash[data_val]])
#                     sampling_positions.append(int(data_val))
#             samples_RI = get_RI(samples_true, sampleslabel_pred)
#             avg_RI += samples_RI
#
#         # 计算平均 RI
#         avg_RI /= 10
#         data_reduction_rate /= 10
#
#         # 更新最高平均 RI 和相关参数
#         if avg_RI > max_avg_RI:
#             max_avg_RI = avg_RI
#             max_avg_RI_dmax = dmax
#             max_avg_RI_well_samples_length = len(well_samples)
#
#         dmax_values.append(dmax)
#         avg_RI_values.append(avg_RI)
#         # 计算数据缩减率
#         data_reduction_rate += len(well_samples) / len(data)
#
#
#
#     # 将结果添加到 DataFrame
#     results.loc[len(results)] = [dmax, avg_RI, data_reduction_rate]
#
# # 将 DataFrame 写入 Excel 文件
# results.to_excel('result.xlsx', index=False)
#
# # 输出结果
# print(f"最高平均 RI 的 dmax: {max_avg_RI_dmax}")
# print(f"最高平均 RI: {max_avg_RI}")
# print(f"最高 RI 的 well_samples 的长度: {max_avg_RI_well_samples_length}")
#
#
#


    # data2 = pd.read_csv('results/s_sampled_data.csv', header=None)
    # X = data2.iloc[:,1:].values
    # # scaler = StandardScaler()
    # # X_scaled = scaler.fit_transform(X)
    # # # 2、PCA降维
    # # pro_data = PCA_DimRed(X_scaled, 2)
    # # pro_array = np.array(pro_data)
    # # plt.figure(figsize=(5,5))
    # # plt.scatter(pro_array[:, 0], pro_array[:, 1])
    # plt.plot(X[:, 0], X[:, 1], ".b", markersize=6)
    # plt.show()
    #
    # data3 = pd.read_csv('results/s_well_samples.csv', header=None)
    # X = data3.iloc[:,1:].values
    # plt.plot(X[:, 0], X[:, 1], ".b", markersize=6)
    # plt.show()

    # # 测试采样的去噪能力
    # N = len(data)
    # k1 = 0.9
    # K = int(k1 * math.sqrt(N))
    #
    # b1 = 0.5
    # b = b1 * len(input_data)
    # proarray = np.array(input_data)
    # sampled_data = density_bias_sampling(input_data,0.1,b)
    # plt.figure(figsize=(5,5))
    # plt.scatter(sampled_data[:, 1], sampled_data[:, 2])
    # plt.show()
