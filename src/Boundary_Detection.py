import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


#DPC算法
def distance(x, y):
    return np.linalg.norm(x - y)


def getDistanceMatrix(data):
    # 计算距离矩阵
    N, D = data.shape
    dists = np.zeros([N, N])
    for i in range(N):
        for j in range(N):
            dists[i, j] = distance(data[i, :], data[j, :])
    return dists


def select_dc(dists):
    # 计算dc，也可以手动输入，此处没有实现手动输入
    # 不使用np.percentile()，是因为dists有部分重复值、0值
    N, D = dists.shape
    dists_flat = np.reshape(dists, N * N)
    dists_sort = np.sort(dists_flat)
    position = int(N * (N - 1) * 0.03)
    # 将距离矩阵排序后取第2%个，可以调整该百分比使聚类效果更加
    dc = dists_sort[position + N]
    return dc


def calculate_rho(dists, dc, method=None):
    """
    计算ρ
    :param method:
    选择方法，默认为截断核
    传入任意参数，即可选择高斯核
    建议小规模数据选择高斯核，因为该方法计算出来带小数，比较更准确
       大规模数据选择截断核，效率更高
    """
    N = dists.shape[0]
    rho = np.zeros(N)
    # 截断核:(适合大规模数据)在dc区域内有多少个点
    if method == None:
        for i in range(N):
            for j in range(N):
                if dists[i, j] < dc:
                    rho[i] += 1
            rho[i] -= 1
        rho = np.sum(dists < dc, axis=1) - 1
        # 以上可以用向量化代替，效率更高
        # rho[i] = np.where(dists[i,:]<dc)[0].shape[0]-1

    # 高斯核:(适合小规模数据)
    else:
        for i in range(N):
            rho[i] = np.sum(np.exp(-(dists[i, :] / dc) ** 2)) - 1
    return rho


def calculate_deltas(dists, rho):
    # 计算δ
    N = dists.shape[0]
    deltas = np.zeros(N)
    neighbors = np.zeros(N)  # 密度更高，且距离最近的 点的 索引
    for i in range(N):
        deltas[i] = dists[i, 0]  # 相当于中间值(可用一个大值代替，但不严谨)
        for j in range(N):
            # 要求满足， ρ更大 且 距离最近
            if rho[j] > rho[i] and dists[i, j] < deltas[i]:
                deltas[i] = dists[i, j]
                neighbors[i] = j
    return deltas, neighbors


def clusters(dists, rho, deltas, nerghbers, k=0):
    """
    找出中心点并进行聚类，可分步
    :param k: 默认为0，代表自动确定中心点
              若传入值则确定多少个k中心点
    """
    N, D = dists.shape
    labels = np.full(N, -1)
    cluster = 0

    if k == 0:
        # 自动确定中心点，并对中心点进行聚类
        # 设置聚类参数,可以使用np.percentile()函数取中位数
        rho_threshold = (np.min(rho) + np.max(rho)) / 2
        deltas_threshold = (np.min(deltas) + np.max(deltas)) / 2
        # rho_threshold = np.percentile(rho, 50)
        # delta_threshold = np.percentile(deltas, 50)
        for i in range(N):
            if rho[i] > rho_threshold and deltas[i] > deltas_threshold:
                labels[i] = cluster
                cluster += 1
                # 画中心点
                # plt.scatter(data[i,0], data[i,1], color="k", marker="+", s = 200)

    else:
        # 手动输入聚类数k,选择ρ*δ最大的k个，作为中心点，并聚类
        rho_deltas = rho * deltas
        center = np.argsort(-rho_deltas)
        for i in range(k):
            labels[center[i]] = i
            # 画中心点
            # plt.scatter(data[center[i], 0], data[center[i], 1], color="k", marker="+", s=250)

    # 对非中心点进行聚类
    # 从密度最高开始，将他们分给比它们密度更高且距离最近的点的类
    rho_sort = np.argsort(-rho)
    for i in rho_sort:
        if labels[i] == -1:
            labels[i] = labels[int(nerghbers[i])]
    return labels

def calculate_nv(x, neighbors):
    u = neighbors - x
    return np.mean(u, axis=0)

def calculate_ui(x, xi):
    return xi - x


def calculate_angle_between_vectors(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 * norm_v2 == 0:
        return np.nan
    else:
        return np.arccos(dot_product / (norm_v1 * norm_v2))
# #论文算法，计算局部密度值
# def getSharedNearestNeighbors(dist_matrix, k):
#     # Calculate shared nearest neighbors for each data object
#     NN = {}
#     for i in range(dist_matrix.shape[0]):
#         sorted_indices = np.argsort(dist_matrix[i, :])
#         NN[i] = sorted_indices[1:k+1]
#     return NN
#
# def computeLocalDensity(data, NN, k):
#     N, D = data.shape
#     rho = np.zeros(N)
#     for i in range(N):
#         sum_weights = 0
#         for j in range(k):
#             shared_NN_count = len(np.intersect1d(NN[i], NN[NN[i][j]]))
#             weight = shared_NN_count / k
#             sum_weights += weight
#         rho[i] = sum_weights / (N * getVolume(D))
#     return rho
# def getVolume(dimension):
#     # Estimate volume of high-dimensional sphere
#     return np.pi**(dimension/2) / np.math.gamma(dimension/2 + 1)
import numpy as np
import math

def mark_boundary_objects(data, K,rho):
    print('计算边界点')
    # X = data[:, 1:]
    FirstBP = []
    SecBP = []
    X = data[:, 1:]
    for d in data:
        x = d[1:]
        distances = np.linalg.norm(X - x, axis=1)
        indices = np.argsort(distances)
        neighbors = X[indices[1:K + 1]]  # Exclude x itself
        # avg_distance = np.mean(distances[indices[1:K + 1]])
        nv = calculate_nv(x, neighbors)
        # u_vectors = [calculate_ui(x, neighbor) for neighbor in neighbors]
        alphas = np.arccos(np.dot(neighbors - x, nv) / (np.linalg.norm(neighbors - x) * np.linalg.norm(nv)))
        count = np.sum(alphas <= np.pi / 2)
        if count / K >= 0.9:#二维数据为0.75，高维数据为0.9
            FirstBP.append(d)

            # #DPC
    # dists = getDistanceMatrix(X)
    # dc = select_dc(dists)
    # rho = calculate_rho(dists, dc, "gasstion")
    # deltas, neighbors = calculate_deltas(dists, rho)
    for i in range(len(data)):
        Rho_mean = np.mean(rho)
        std = np.std(rho)
        Q1_i = np.percentile(rho, 25)
        Q3_i = np.percentile(rho, 75)
        TH_rho_i = 2 * (Q3_i - Q1_i)
        # TH_rho_i = Rho_mean+2*std
        if rho[i] < TH_rho_i:
            SecBP.append(tuple(data[i]))

    # Convert lists of tuples back to NumPy arrays
    FirstBP = np.array(FirstBP)
    SecBP = np.array(SecBP)

    Boundary = np.array(list(set(tuple(row) for row in FirstBP) & set(tuple(row) for row in SecBP)))
    print('BBB',len(Boundary))
    # Boundary = np.array(list(set(tuple(row) for row in SecBP)))
    Internal = np.array([x for x in data if tuple(x) not in set(tuple(row) for row in Boundary)])
    print('I',len(Internal))

    print('计算边界点完成')


    # X_index = X[:, 0]  # Extract indices from the first column
    # Boundary = np.array(list(set(tuple(row) for row in FirstBP) & set(tuple(row) for row in SecBP)))
    # # Boundary = np.array(list(set(tuple(row) for row in FirstBP)))
    # Internal = np.array([x for x in X if tuple(x) not in set(tuple(row) for row in Boundary)])
    #
    # boundary_indices = [i for i, x in enumerate(X) if tuple(x[1:]) in set(tuple(row) for row in Boundary)]
    # internal_indices = [i for i, x in enumerate(X) if tuple(x[1:]) in set(tuple(row) for row in Internal)]
    # # boundary_indices = [i for i, x in enumerate(X) if tuple(x) in set(tuple(row) for row in Boundary)]
    # # internal_indices = [i for i, x in enumerate(X) if tuple(x) in set(tuple(row) for row in Internal)]
    # print('len(well_samples):',len(X))
    # print("X_index[boundary_indices] 的维度信息：", len(boundary_indices))
    # print("Boundary 的维度信息：", len(Boundary))
    # # Add index column to the beginning of Boundary and Internal arrays
    # Boundary2 = np.column_stack((X_index[boundary_indices].reshape(-1, 1), Boundary))
    # Internal2 = np.column_stack((X_index[internal_indices].reshape(-1, 1), Internal))

    # Find the common rows between FirstBP and SecBP
    # Boundary = np.array([row for row in FirstBP if row in SecBP])
    #
    # # Find the rows in X that are not in Boundary
    # Internal = np.array([x for x in X if x not in Boundary])
    #
    # # Get the indices of Boundary and Internal rows in X
    # boundary_indices = [i for i, x in enumerate(X) if x in Boundary]
    # internal_indices = [i for i, x in enumerate(X) if x in Internal]
    #
    # # Add index column to the beginning of Boundary and Internal arrays
    # Boundary2 = np.column_stack((X_index[boundary_indices].reshape(-1, 1), Boundary))
    # Internal2 = np.column_stack((X_index[internal_indices].reshape(-1, 1), Internal))
    # print(Boundary2)

    # plot_boundary(Boundary, Internal)

    # print('BBB',Boundary2)
    return Boundary, Internal

def plot_boundary(Boundary, Internal):
    # Plotting the scatter plot with boundary objects as red points
    plt.figure(figsize=(12, 8))

    # Plot all points in X as blue points
    plt.plot(Internal[:, 1], Internal[:, 2], ".b", markersize=6, label='Internal Objects')

    # Plot boundary objects as red points
    plt.plot(Boundary[:, 1], Boundary[:, 2], ".r", markersize=6, label='Boundary Objects')

    plt.title('Boundary Objects and Internal Objects Scatter Plot')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid()
    plt.show()
    plt.close()


if __name__ == "__main__":
    # Load dataset X and set parameters K and TH_rho
    data = np.loadtxt('../data/original/idData/shuttle-5w8(2).csv', delimiter=',')
    X = data[:, :-1]
    N = len(X)
    print(N)
    k1 = 0.9
    K = int(k1 * math.sqrt(N))
    print(K)
    # #DPC
    dists = getDistanceMatrix(X[:, 1:])
    dc = select_dc(dists)
    # rho = calculate_rho(dists, dc, "gasstion")
    rho = calculate_rho(dists, dc)
    deltas, neighbors = calculate_deltas(dists, rho)
    # Get the set of boundary objects and internal objects
    Boundary, Internal = mark_boundary_objects(X, K,rho)
    print('Boundary:', len(Boundary))
    print('Internal:', len(Internal))


    # print("边界对象集合：", Boundary)
    # print("内部对象集合：", Internal)
    # print('采样率：', len(Boundary) / N)
    #
    # # Plotting the scatter plot with boundary objects as red points
    # plt.figure(figsize=(12, 8))
    #
    # # Plot all points in X as blue points
    # plt.plot(X[:, 1], X[:, 2], ".b", markersize=6, label='Internal Objects')
    #
    # # Plot boundary objects as red points
    # plt.plot(Boundary[:, 1], Boundary[:, 2], ".r", markersize=6, label='Boundary Objects')
    #
    # plt.title('Boundary Objects and Internal Objects Scatter Plot')
    # plt.xlabel('X')
    # plt.ylabel('Y')
    # plt.legend()
    # plt.grid()
    # plt.show()

