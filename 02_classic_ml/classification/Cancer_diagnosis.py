
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import linear_model

# با استفاده از دیتاست اماده خوش خیم بودن یا بدخیم بودن سرطان را تشخیص میدهیم

data=pd.read_csv("data/cancer.csv")

#print(data.head())
#print(data.info())
#print(data.describe())

# حذف دو ستونی که استفاده نمیکنیم
data=data.drop(["Unnamed: 32","id"],axis=1)

# تبدیل حروف ستونی که مشخص میکند سرطان خوش خیمه یا بدخیمه
# به صفر و یک تبدیل میکنیم که مدل ما متوجه شود
data['diagnosis'] = np.where(data.diagnosis == "M", 1, 0)

y=data.diagnosis
x0= data.drop(["diagnosis"],axis=1)

# نرمالایز کردن دیتا ها
x= ((x0 - np.min(x0)) /  (np.max(x0) - np.min(x0) )) 
#print(x)



x_train, x_test, y_train, y_test = train_test_split( x, y, test_size = 0.15, random_state = 42)
robot = linear_model.LogisticRegression()

# مقداریه برای تکرار یادگیری مدل بیشتر بشه دقتش بالاتر میشه
robot.max_iter=100000

robot.fit(x_train, y_train)


# تست کردن
t = robot.predict(x_test)
v = y_test == t
print(v)
v = v.reset_index()
v = v.diagnosis
n = 0
for i in v:
    if i == False:
        n = n + 1

print(n, '/', len(v))

# درصد درست کار کردن برنامه
print (100-(n*100)/len (v))

# درصد خطای برنامه
print ((n*100)/len (v))



