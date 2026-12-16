
import numpy as np
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn import linear_model
import matplotlib.pyplot as plt

# کد تمیز و پیشرفته جلسه سوم

# بخش ۲: تنظیمات اولیه و متغیرهای سراسری
# ============================================================
base_size_x = 8          # عرض تصویر کوچک شده برای ورودی مدل
base_size_y = 32         # ارتفاع تصویر کوچک شده برای ورودی مدل
base_size = base_size_x * base_size_y  # تعداد پیکسل‌های هر تصویر (۸×۳۲ = ۲۵۶)

boxes = np.empty((0, 4), dtype=int)   # (استفاده نشده، اما نگه داشته شده)
pelak_name = "pelak/pelak.png"             # نام فایل پلاک (برای تست)


# بخش ۳: تابع بارگذاری و مسطح‌سازی یک تصویر
# ============================================================
def loadflattenimage(imageadd):
    """
    تصویر را به‌صورت خاکستری خوانده، به اندازه (base_size_x, base_size_y) تغییر اندازه می‌دهد
    و سپس به یک بردار یک‌بعدی (flat) تبدیل می‌کند.
    """
    img = cv2.resize(cv2.imread(imageadd, 0), (base_size_x, base_size_y)).flatten()
    return img

# ============================================================
# بخش ۴: خواندن دیتاست (پوشه‌های ۱ تا ۹) و ساخت داده‌های آموزشی
# ============================================================
ds_images = np.empty((0, base_size), dtype=int)   # ماتریس ویژگی‌ها (تصاویر)
ds_nos = np.empty((0), dtype=int)                # برچسب‌ها (ارقام ۱ تا ۹)

for dirno in range(1, 10):                       # پوشه‌های 'dataset/1' تا 'dataset/9'
    files = os.listdir("data/pelak/" + str(dirno))
    for filename in files:
        im = loadflattenimage("data/pelak/" + str(dirno) + "/" + filename)
        ds_images = np.append(ds_images, [im], axis=0)
        ds_nos = np.append(ds_nos, dirno)

# ============================================================
# بخش ۵: تقسیم داده‌ها به آموزش و تست و آموزش مدل رگرسیون لجستیک
# ============================================================
x_train, x_test, y_train, y_test = train_test_split(
    ds_images, ds_nos, test_size=0.2, random_state=42
)

model = linear_model.LogisticRegression()
model.max_iter = 100000
model.fit(x_train, y_train)          # یا می‌توان از کل دیتا استفاده کرد: model.fit(ds_images, ds_nos)

# پیش‌بینی روی داده‌های تست برای ارزیابی
out = model.predict(x_test)
accuracy = sum([x == y for x, y in zip(out, y_test)]) / len(y_test)
print(f"دقت مدل روی تست: {accuracy * 100:.2f}%")

# ============================================================
# بخش ۶: خواندن تصویر اصلی حاوی پلاک و برش ناحیه پلاک
# ============================================================
pelak_name = "data/pelak/pelak.png"                    # نام فایل تصویر ورودی
pelak_base = cv2.imread(pelak_name)        # خواندن تصویر رنگی
pelak_base2 = pelak_base.copy()            # کپی برای استفاده احتمالی

# برش ناحیه پلاک (مختصات دستی بر اساس تصویر)
#pelak_base = pelak_base[294:332, 227:432]  # برش پلاک از تصویر بزرگ

# تغییر اندازه پلاک به ابعاد استاندارد (۴۱۰×۹۰) برای پردازش بهتر
pelak_base = cv2.resize(pelak_base, (410, 90))
pelak = pelak_base.copy()                  # کپی برای پردازش باینری

# ============================================================
# بخش ۷: پیش‌پردازش تصویر پلاک (خاکستری، بلور، آستانه‌گیری)
# ============================================================
pelak = cv2.cvtColor(pelak, cv2.COLOR_BGR2GRAY)   # تبدیل به خاکستری
pelak = cv2.blur(pelak, (3, 3))                   # کاهش نویز با بلور
_, pelak = cv2.threshold(pelak, 64, 255, cv2.THRESH_BINARY)  # دودویی‌سازی
pelak = cv2.blur(pelak, (3, 3))                   # بلور مجدد برای نرم‌تر شدن لبه‌ها

# ============================================================
# بخش ۸: محاسبه پروفایل عمودی (تعداد پیکسل‌های سیاه در هر ستون)
# ============================================================
plot = 90 - np.sum(pelak, axis=0, keepdims=True) / 255
# plot[0] یک آرایه به طول ۴۱۰ است که مقدار روشنایی هر ستون را نشان می‌دهد.
# هرچه مقدار بیشتر باشد، ستون تیره‌تر (حروف بیشتر) است.

# رسم پروفایل (اختیاری)
plt.plot(plot[0])
plt.title("پروفایل عمودی پلاک")
plt.show()

# ============================================================
# بخش ۹: پارامترهای تشخیص کاراکترها
# ============================================================
linethreshold = 5          # آستانه تشخیص وجود کاراکتر در ستون
min_width = 15             # حداقل عرض مجاز برای یک کاراکتر
max_width = 50             # حداکثر عرض مجاز برای یک کاراکتر (بیشتر از آن فاصله محسوب می‌شود)

start_index = 0
end_index = 0
prev_value = 0
final_number = ""          # رشته نهایی تشخیص داده شده

# ============================================================
# بخش ۱۰: پیمایش پروفایل برای یافتن مرز هر کاراکتر
# ============================================================
for index, plot_value in enumerate(plot[0]):
    # شروع یک کاراکتر: مقدار از پایین‌تر از آستانه به بالاتر می‌رود
    if plot_value >= linethreshold and prev_value < linethreshold:
        start_index = index

    # پایان یک کاراکتر: مقدار از بالاتر از آستانه به پایین‌تر می‌رود
    if plot_value < linethreshold and prev_value >= linethreshold:
        width = index - start_index
        # اگر عرض بسیار بزرگ باشد، احتمالاً فاصله بین دو کاراکتر است
        if width > max_width:
            final_number += " "   # (اختیاری) برای نمایش فاصله

        # اگر عرض در محدوده مجاز باشد، آن را به عنوان یک کاراکتر در نظر می‌گیریم
        if min_width < width < max_width:
            end_index = index
            # رسم مستطیل دور کاراکتر روی تصویر رنگی (برای نمایش)
            cv2.rectangle(pelak_base, (start_index, 0), (end_index, 89), (255, 255, 0), 1)

            # استخراج بخش مربوط به کاراکتر از تصویر باینری و رنگی
            new_pic = pelak[:, start_index:end_index]
            new_piccolor = pelak_base[:, start_index:end_index]  # برای نمایش

            # تبدیل کاراکتر به ابعاد ورودی مدل (۸×۳۲) و مسطح‌سازی
            new_picf = cv2.resize(new_pic, (base_size_x, base_size_y)).flatten()

            # پیش‌بینی رقم توسط مدل
            out = model.predict([new_picf])
            print(out[0], end="")          # چاپ رقم بدون خط جدید
            final_number += str(out[0])    # اضافه کردن به رشته نهایی

            # (اختیاری) نمایش هر کاراکتر جداگانه
            # cv2.imshow('char', new_piccolor)
            # cv2.waitKey(0)

    prev_value = plot_value

# ============================================================
# بخش ۱۱: اضافه کردن نوار سفید در پایین تصویر برای نوشتن نتیجه
# ============================================================
zirepelak = pelak_base[0:50].copy()          # کپی از بخش بالایی (برای زمینه سفید)
zirepelak[0:50, :] = 255                     # سفید کردن آن
pelak_base = np.append(pelak_base, zirepelak, axis=0)  # چسباندن به پایین تصویر

# نوشتن عدد تشخیص داده شده روی تصویر
cv2.putText(pelak_base, "pelak : " + final_number, (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 255), 1, cv2.LINE_AA)

print("\n" + str(final_number))   # چاپ نهایی در کنسول

# ============================================================
# بخش ۱۲: نمایش نتایج
# ============================================================
cv2.imshow('Pelak with boxes', pelak_base)   # تصویر با مستطیل‌ها و متن
cv2.waitKey(0)

cv2.imshow('Binary Pelak', pelak)            # تصویر دودویی پلاک
cv2.waitKey(0)

cv2.destroyAllWindows()