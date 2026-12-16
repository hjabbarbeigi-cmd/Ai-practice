
# میخواهم برنامه ای بنویسم که از کتابخانه اعداد دست نویس استفاده کند
# با روش کلاسترینگ ده تا خوشه درست کند و اداد را دسته بندی کند


import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits

# بارگذاری دیتاست اعداد دست نویس
digit = load_digits()

# تصاویر (هر تصویر 64 ویژگی دارد)
X = digit.data

# جواب واقعی (فقط برای مقایسه)
y = digit.target

print("تعداد تصاویر:")
print(X.shape)

# ساخت مدل KMeans با 10 خوشه
kmeans = KMeans(n_clusters=10, random_state=42)

# آموزش مدل
kmeans.fit(X)

# شماره خوشه هر تصویر
clusters = kmeans.predict(X)

print("شماره خوشه هر تصویر:")
print(clusters)

# مراکز خوشه ها
centers = kmeans.cluster_centers_

# نمایش مرکز هر خوشه
fig, axes = plt.subplots(2, 5, figsize=(8,4))

for i, ax in enumerate(axes.flat):
    ax.imshow(centers[i].reshape(8,8), cmap='gray')
    ax.set_title(f"Cluster {i}")
    ax.axis("off")

plt.show()