
# برنامه ای بنویسید که از دیتیابیس اعداد دست نویس اماده استفاده کند
# و بجای یادگیری تمام اعداد فقط اعداد  یک و دو را یادبگیرد

from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn import datasets

# بارگذاری دیتاست
digit = datasets.load_digits()

# فقط اعداد 1 و 2 را انتخاب کن
mask = (digit.target == 1) | (digit.target == 2)

# عکس‌های مربوط به 1 و 2
x = digit.data[mask]

# برچسب‌های مربوط به 1 و 2
y = digit.target[mask]

print(x.shape)
print(y)

# تقسیم داده‌ها
X_train, X_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# ساخت مدل
model = linear_model.LogisticRegression(max_iter=1000)

# آموزش مدل
model.fit(X_train, y_train)

# پیش‌بینی
out = model.predict(X_test)

print("پیش‌بینی مدل:")
print(out)

print("جواب واقعی:")
print(y_test)

# محاسبه خطا
er = y_test - out

p = 0
l = 0

for i in er:
    if i == 0:
        p += 1
    else:
        l += 1

print("تعداد پیش‌بینی درست:", p)
print("تعداد پیش‌بینی غلط:", l)

# نمایش اولین عکس
plt.imshow(digit.images[mask][0], cmap="gray")
plt.title(f"Label = {y[0]}")
plt.show()