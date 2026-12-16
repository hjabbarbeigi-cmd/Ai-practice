import matplotlib.pyplot as plt
# برای قشنگ تر کشیدن نمودار ها
import seaborn as sns; sns.set()
import numpy as np
from sklearn.cluster import KMeans
# ساخت دیتابیس الکی
from sklearn.datasets import make_blobs

# ساخت یک دیتابیس الکی
X, y_true = make_blobs(n_samples=400, centers=4, cluster_std=0.60, random_state=0)

plt.scatter(X[:, 0], X[:, 1], s=20)
plt.show()

kmeans = KMeans(n_clusters=4)
kmeans.fit(X)
KMeans(n_clusters=4)
out_robot = kmeans.predict(X)

plt.scatter(X[:, 0], X[:, 1], c=out_robot, s=10, cmap='cool')
centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='blue', s=100, alpha=0.9)
plt.show()




