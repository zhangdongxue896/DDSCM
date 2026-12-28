import pandas as pd
import sys
import random
import time
import numpy as np
import pandas.compat as ct
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# train_data = pd.read_csv('../data/original/idData/1w.csv', header=None)
#reading_data
# train_data=pd.read_csv('bio_train.dat',header=None,delimiter='\t')


# # calculation of mean for lightweight coreset
# st = time.time()
# mean = train_data.iloc[:, 3:].mean()
#
# # calculation of q for lightweight coreset
# distances = np.sum((train_data.iloc[:, 3:] - mean) ** 2, axis=1)
# distances = distances / np.sum(distances, axis=0)
# prob = 0.5 * 1 / len(train_data) + 0.5 * distances
# add = time.time() - st

# # function to get coreset of size m using protras algorithm
# def farthestfirst(train_data,m):
#     centers = []
#     distances = []
#     centers.append(random.randint(0, len(train_data)))
#     min_val = np.full((len(train_data), 1), np.inf)
#     cur = 0
#     while(len(centers) < m):
#         if cur == 0:
#             distances = np.linalg.norm(train_data.iloc[:, 1:-1] - train_data.iloc[centers[cur], 1:-1], axis=1, keepdims=True)
#         else:
#             d_latest = np.linalg.norm(train_data.iloc[:, 1:-1] - train_data.iloc[centers[cur], 1:-1], axis=1, keepdims=True)
#             distances = np.concatenate((distances, d_latest), axis=1)
#         arg_mins = np.argmin(distances, axis=1)
#         max_wd = 0
#         pt = -1
#         for i in range(cur+1):
#             indices = np.where(arg_mins == i)[0]
#             p = np.max(distances[indices, i])
#             max_val = p * len(indices)
#             if max_wd < max_val:
#                 max_wd = p
#                 pt = indices[np.argmax(distances[indices, i])]
#         centers.append(pt)
#         cur += 1
#     return train_data.iloc[centers]


def farthestfirst(train_data, m):
    if m > train_data.shape[0]:  # 检查中心点数量是否超过数据行数
        raise ValueError("Number of centers (m) should not be greater than the number of rows in train_data.")

    centers = [random.randint(0, train_data.shape[0] - 1) for _ in range(min(m, train_data.shape[0]))]
    distances = []
    min_val = np.full((len(train_data), 1), np.inf)
    cur = 0

    while len(centers) < m:
        if cur == 0:
            distances = np.linalg.norm(train_data.iloc[:, 1:-1] - train_data.iloc[centers[cur], 1:-1], axis=1,
                                       keepdims=True)
        else:
            d_latest = np.linalg.norm(train_data.iloc[:, 1:-1] - train_data.iloc[centers[cur], 1:-1], axis=1, keepdims=True)
            distances = np.concatenate((distances, d_latest), axis=1)

        arg_mins = np.argmin(distances, axis=1)
        max_wd = 0
        pt = -1
        for i in range(cur + 1):
            indices = np.where(arg_mins == i)[0]
            if len(indices) > 0:  # 避免空索引
                p = np.nanmax(distances[indices, i])
                max_val = p * len(indices)
                if max_wd < max_val:
                    max_wd = p
                    pt = indices[np.argmax(distances[indices, i])]
        if pt >= train_data.shape[0]:  # 如果找到的索引超出范围，跳过并继续下一轮循环
            continue
        centers.append(pt)
        cur += 1

    return train_data.iloc[centers, :]
if __name__ == "__main__":

    data = pd.read_csv('../data/original/idData/8k.csv', header=None)
    X1 = data.iloc[:, 1:-1].values
    coreset = farthestfirst(data,1000)
    # print(coreset)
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



#function to calculate quantization error
def objective_function(df,centers,weights):
    min_val=np.full((len(df),1),np.inf)
    for j in centers:
        ar=np.linalg.norm(df-j,axis=1,keepdims=True)
        np.amin(np.concatenate((min_val,ar),axis=1),axis=1,keepdims=True,out=min_val)
    #print(min_val.shape,weights.shape)
    return np.matmul(weights,min_val).ravel()[0]
# function to perform experiments on ProTras with coreset size=m
def evaluate_fft(data,m,centers=50):
    start=time.time()
    coreset=farthestfirst(data,m)
    # print('coreset:',coreset)
    end=time.time()-start
    res=KMeans(n_clusters=centers,n_init=50).fit(coreset)
    loss=objective_function(coreset,res.cluster_centers_,np.ones((1,m)))
    print("loss for ",m," samples for farthest first = ",loss)
    print("total time taken is",time.time()-start)
    return loss,end

# np.random.seed(0)
# data = np.random.randn(100, 2)
# df = pd.DataFrame(data, columns=['x', 'y'])
#
# # 调用 farthestfirst 函数，选择 10 个聚类中心
# sampled_df = farthestfirst(df, 10)
#
# # 绘制原始数据集和采样数据集的散点图
# plt.scatter(df['x'], df['y'], color='blue', marker='o', label='Original Data')
# plt.scatter(sampled_df['x'], sampled_df['y'], color='red', marker='x', label='Sampled Data')
# plt.legend(loc='upper left')
# plt.show()


    # fft_loss, fft_time = [], []
    # for i in [100, 200, 500, 1000]:
    #     loss, tme = evaluate_fft(data,i)
    #     fft_time.append(tme)
    #     fft_loss.append(loss)
    # print(fft_time)






# function to perform experiments on lightweight coreset with coreset size=m
# def evaluate_coreset(m,centers=50):
#     start=time.time()
#     coreset,weights=getcoreset(m)
#     end=time.time()-start+add
#     res=KMeans(n_clusters=centers,n_init=50).fit(coreset)
#     loss=objective_function(coreset,res.cluster_centers_,weights)
#     print("loss for ",m," samples for lightweight coreset = ",loss)
#     print("total time taken is",time.time()-start)
#     return loss,end

#
# # function to perform experiments on Uniform subsampling with coreset size=m
# def evaluate_uniform(m,centers=50):
#     start=time.time()
#     indices=np.random.choice(range(len(train_data)),m,replace=True)
#     coreset=train_data.iloc[indices,3:]
#     end=time.time()-start
#     res=KMeans(n_clusters=centers,n_init=50).fit(coreset)
#     loss=objective_function(coreset,res.cluster_centers_,np.ones((1,m)))
#     print("loss for ",m," samples for uniform sampling = ",loss)
#     print("total time taken is",time.time()-start)
#     return loss,end
#
# if __name__ == "__main__":
#     # calculation of quantization error on full dataset
#     start = time.time()
#     res = KMeans(n_clusters=50).fit(train_data.iloc[:, 3:])
#     loss_full = objective_function(np.array(train_data.iloc[:, 3:]), res.cluster_centers_,
#                                    np.ones((1, len(train_data))))
#     print("loss for full dataset is ", loss_full)
#     print("total time taken is", time.time() - start)
#
#     # experiments on lightweight coreset
#     uniform_time = []
#     uniform_loss = []
#     fft_loss, fft_time = [], []
#     lcoreset_loss, lcoreset_time = [], []
#     for i in [100, 200, 500, 1000]:
#         loss, tme = evaluate_coreset(i)
#         lcoreset_time.append(tme)
#         lcoreset_loss.append(loss)
#     a = []
#     a.append('Sequence_id')
#     a.append('Example_id')
#     a.append('Homologous')
#     for i in range(74):
#         a.append('feature_' + str(i))
#     train_data.columns = a
#
#     # experiments on uniform subsampling
#     for i in [100, 200, 500, 1000]:
#         loss, tme = evaluate_uniform(i)
#         uniform_time.append(tme)
#         uniform_loss.append(loss)
#
    # experiments on ProTras
    # for i in [100, 200, 500, 1000]:
    #     loss, tme = evaluate_fft(i)
    #     fft_time.append(tme)
    #     fft_loss.append(loss)
    # print(fft_time)
#
#     # calculation of relative error
#     loss1, loss2, loss3 = [], [], []
#     for i in range(4):
#         loss1.append(abs(uniform_loss[i] - loss_full) / loss_full)
#         loss2.append(abs(lcoreset_loss[i] - loss_full) / loss_full)
#         loss3.append(abs(fft_loss[i] - loss_full) / loss_full)
#
#     # generate plot of coreset size vs relative error
#     plt.plot([100, 200, 500, 1000], loss1, color='green', linestyle='dashed', label='uniform_sampling')
#     plt.plot([100, 200, 500, 1000], loss2, color='blue', linestyle=':', label='coreset_sampling')
#     plt.plot([100, 200, 500, 1000], loss3, color='red', linestyle='-', label='fft based sampling')
#     plt.xlabel('coreset size')
#     plt.ylabel('relative error')
#     plt.legend(['uniform', 'lightweight_coreset', 'fft based'])
#     plt.title('Comparison of relative error ')
#     plt.savefig('comp.png')
#
#     # generate plot of coreset size vs time
#     plt.plot([100, 200, 500, 1000], uniform_time, color='green', linestyle='-')
#     plt.plot([100, 200, 500, 1000], lcoreset_time, color='blue', linestyle='--')
#     plt.plot([100, 200, 500, 1000], fft_time, color='red', linestyle='--')
#     plt.xlabel('coreset_size')
#     plt.ylabel('time(In seconds)')
#     plt.legend(['uniform', 'lightweight_coreset', 'fft based'])
#     plt.title('Comparison of time ')
#     plt.savefig('time.png')



