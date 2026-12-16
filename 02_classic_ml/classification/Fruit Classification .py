
import pandas as pd
from pandas.plotting import scatter_matrix
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
#  برای نرمال سازی
from sklearn.preprocessing import MinMaxScaler
# مدل یادگیری رگریشن
from sklearn.linear_model import LogisticRegression
# مدل یادگیری درختی
from sklearn.tree import DecisionTreeClassifier
# مدل یادگیری سوم
from sklearn.neighbors import KNeighborsClassifier



fruits=pd.read_table("data/fruit.txt")
print(fruits.head())

# گروه بندی بر اساس اسم میوه و تعداد هر گروه
print(fruits.groupby("fruit_name").size())

# جدا کردن ایکس و ایگرگ
X=fruits[["mass","width","height","color_score"]]
y=fruits["fruit_label"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)


# نرمال سازی داده ها یعنی مقدار داده بین 0 تا 1 مشود
# یک شی میسازیم
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



# نشون دادن نمودار برای تحلیل داده
#اینجا داریم رنگ‌بندی نمودار را مشخص می‌کنیم.
cmap = plt.colormaps['gnuplot']

#Scatter Matrix می‌آید این ویژگی‌ها را دوتادوتا با هم مقایسه می‌کند.
# اندازه‌ی کل نمودار 9×9 باشد.»
# نگ نقاط را بر اساس نوع میوه مشخص کن نقاط دایره‌ای باشد  و اندازه‌شان 40 باشد،
scatter = scatter_matrix(X, c=y, marker='o', s=40, hist_kwds={'bins':15}, 
                         figsize=(9,9), cmap=cmap)

#عنوان کلی برای کل شکل.
plt.suptitle('Scatter-matrix for each input variable')

# بالای کل Scatter Matrix قرار می‌گیرد.
plt.savefig('fruits_scatter_matrix')
#plt.show()




# ساخت مدل رگریشن
model1=LogisticRegression()
model1.fit(X_train,y_train)
predict1=model1.predict(X_test)
#print(predict1)
#print(y_test)
# درصد درست بودن پیش بینی مدل
#print(model1.score(X_test,y_test))



# مدل دسیژن تری دقت بالاتری اینجا داره
model2=DecisionTreeClassifier()
model2.fit(X_train,y_train)
predict2=model2.predict(X_test)
#print(predict2)
#print(y_test)
#print(model2.score(X_test,y_test))


# مدل دسیژن تری دقت بالاتری اینجا داره
model3=KNeighborsClassifier()
model3.fit(X_train,y_train)
predict3=model3.predict(X_test)
#print(predict3)
#print(y_test)
print(model3.score(X_test,y_test))
