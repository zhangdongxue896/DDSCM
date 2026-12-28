import pandas as pd
import numpy as np
from matplotlib import pyplot as plt


# lightweight coreset subsampling

def lightweight(data, m):
    """Reduces (NxD) data matrix from N to Np data points.
    Args:
        data: ndarray of shape [N, D]
        Np: number of data points in the coreset
    Returns:
        coreset: ndarray of shape [Np, D]
        weights: 1darray of shape [Np, 1]
    """
    N = data.shape[0]
    # compute mean
    u = np.mean(data, axis=0)

    # compute proposal distribution
    q = np.linalg.norm(data - u, axis=1) ** 2
    sum = np.sum(q)
    q = 0.5 * (q / sum + 1.0 / N)

    # get sample and fill coreset
    samples = np.random.choice(N, m, replace=False, p=q)
    coreset = data.iloc[samples]
    weights = 1.0 / (q[samples] * m)

    return coreset





if __name__ == "__main__":
    data = pd.read_csv('../data/original/idData/4k.csv', header=None)
    coreset, weights = lightweight(data, 300)
    print(coreset)

    X = coreset.iloc[:, 1:-1].values
    plt.figure(figsize=(6,6))
    plt.scatter(X[:, 0], X[:, 1], c='b', marker='o')
    plt.show()
