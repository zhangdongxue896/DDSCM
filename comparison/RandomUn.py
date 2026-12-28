"""
Emperical evidence for uniformity
"""
import numpy as np
from matplotlib import pyplot as plt
from reservoir import reservoir
import pandas as pd


# sample_size = 100

# sampler = reservoir.UniformSampler(size=sample_size)
# sampled_data = list(sampler.stream_sample(data))
#
# print(sampled_data)


# sampler = reservoir.UniformSampler(size=sample_size)
# sampled_indices = list(sampler.stream_sample(range(len(data))))
#
# sampled_data = data.iloc[sampled_indices]
#
# print(sampled_data)

def uniform(data, m):
    N = data.shape[0]
    print('n:',N)
    # compute mean
    # get sample and fill coreset
    samples = np.random.choice(N, m, replace=False)
    coreset = data.iloc[samples]
    weights = np.full(m, N / m)

    return coreset

# if __name__ == "__main__":
#     data = pd.read_csv('../data/original/idData/4k.csv', header=None)
#     coreset, weights = uniform(data, 500)
#     print(coreset)

#     X = coreset.iloc[:, 1:-1].values
#     plt.figure(figsize=(6,6))
#     plt.scatter(X[:, 0], X[:, 1], c='b', marker='o')
#     plt.show()