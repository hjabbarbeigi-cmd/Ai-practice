import cv2
import matplotlib.pyplot as plt
# face detection
# در این برنامه من یک عکس از ورودی میگیرم و چشم ها و صورت فرد را تشخیص میدهم

# نمایش عکس
# حانیه نام پنجره است و میتواند هر چیزی باشد
def ishow(image):
    cv2.imshow("حانیه",image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


img=cv2.imread("data/i.jpg")
gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#خوندن مدل تشخیص چهره
face_model=cv2.CascadeClassifier("data/haarcascade_frontalface_default.xml")
#خوندن مدل تشخیص چشم 
eye_model=cv2.CascadeClassifier("data/haarcascade_eye.xml")

# پیدا کردن صورت در تصویر
face=face_model.detectMultiScale(gray)
# پیدا کردن چشم در تصویر
eye=eye_model.detectMultiScale(gray)

print(face)
print("lllllllllllllllllllllll")
print(eye)

img2=img.copy()

#اندازه های مستطیل صورت 
xf=face[0][0]
yf=face[0][1]
xf1=xf + face[0][2]
yf1=yf + face[0][3]

#اندازه های مستطیل چشم  
xe1=eye[0][0]
ye1=eye[0][1]
xe2=xe1 + eye[0][2]
ye2=ye1 + eye[0][3]

xe3=eye[1][0]
ye3=eye[1][1]
xe4=xe3 + eye[1][2]
ye4=ye3 + eye[1][3]

# ساخت مستطیل صورت
out1=cv2.rectangle(img2,(xf,yf),(xf1,yf1),(0,255,0),3)

# ساخت مستطیل چشم ها
out1=cv2.rectangle(img2,(xe1,ye1),(xe2,ye2),(0,255,0),3)
out1=cv2.rectangle(img2,(xe3,ye3),(xe4,ye4),(0,255,0),3)

ishow(out1) 