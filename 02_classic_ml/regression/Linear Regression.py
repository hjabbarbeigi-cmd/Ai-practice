import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt 

# ۱. خوندن فایل
df = pd.read_csv('data/u.csv')

# ۲. تعریف ورودی (۲ تا ستون a و b) و خروجی (c)
x = df[['a', 'b']]   # ← ۲ تا ویژگی
y = df['c']          # ← هدف

# ۳. تقسیم داده‌ها
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# ۴. ساخت و آموزش مدل
reg = linear_model.LinearRegression()
reg.fit(X_train, y_train)

# ۵. پیش‌بینی روی داده‌های تست
out = reg.predict(X_test)

# ۶. نمایش دقت مدل (خیلی مهم!)
print(f"ضریب تعیین (R²): {reg.score(X_test, y_test)}")

# ۷. رسم نمودار مقایسه‌ای (واقعی در برابر پیش‌بینی) ← این بهترین راهه!
plt.figure(figsize=(8, 6))
plt.scatter(y_test, out, color='red', alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('مقادیر واقعی')
plt.ylabel('مقادیر پیش‌بینی شده')
plt.title('مقایسه مقادیر واقعی و پیش‌بینی‌شده')
plt.show()

# ۸. چاپ نتایج
print("پیش‌بینی‌ها:", out)
print("مقادیر واقعی:", y_test.values)

# ۹. پیش‌بینی برای یه داده‌ی جدید (حتماً ۲ تا عدد بده!)
# الان که ۲ تا ویژگی داری، باید یه آرایه با ۲ تا عدد بدی:
num = np.array([[14, 20]])  # ← مثلاً a=14 و b=20
out1 = reg.predict(num)
print(f"پیش‌بینی برای a=14 و b=20 : {out1}")