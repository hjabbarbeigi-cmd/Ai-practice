
#میخواهم برنامه ای بنویسم که عکس چند مربع و دایره را بدهم
# و با استفاده از کلاستر مدل من بتوان  یادبگیرد کدام مربع است و کدام دایره
# اموزش ساخت دیتابیس 

import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from PIL import Image

img=Image.open("data/pic/1.bmp")
# تبدیل عکس به ارایه
arimg=np.array(img)
print(arimg.shape)

# نشان دادن عکس
plt.imshow(arimg)
#plt.show()

#ردیف دهم از 64 ردیف پیکل عکس ما 
#print (arimg[10])

#حذف بعد سوم < همون رنگ های ار جی بی
#arimg2=arimg[:,:,0]

# تبدیل ارایه دو بعدی به ارایه یک بعدی
#arimg3=arimg2.reshape(4096)

# ساخت ایکس ها یا ورودی ها
x = np.empty((0, 4096))   # 4096 = 64*64 (ابعاد هر تصویر)
for i in range(1,18):
    im=Image.open("data/pic/" + str(i) + ".bmp")
    im2=np.array(im)
    
    im3=im2[:,:,0]
    im3=im3.flatten()
    im3=im3/255
    
    x=np.append(x, [im3], axis=0)

# ساخت جواب ها
y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])

# دیتاست ما ساخته شده
print(x[0].shape)

# نشان دادن عکس و ما برای این کار باید ارایه را دو بعدی کنیم
plt.imshow(x[10].reshape(64,64))
#plt.show()

# تقسیم اموزش و تست به صورت رندوم
X_train, X_test , y_train , y_test = train_test_split(x , y , test_size=0.2)
# ساخت مدل
model=linear_model.LogisticRegression()
# یادگیری مدل
model.fit(X_train,y_train)

# چک کردن این که مدل ما چقدر یادگیری داشته
out=model.predict(X_test)
print(out)
print(y_test)

plt.imshow(X_test[0].reshape(64,64))
#plt.show()

#یک عکس جدید بهش میدیم تا مدل را ارزیابی کنیم 
i=Image.open("data/pic/21.bmp")
a=np.array(i)
a=a[:,:,0]
a_flat=a.reshape(4096)
a1=np.array([a_flat])
out2=model.predict(a1)
print(out2)