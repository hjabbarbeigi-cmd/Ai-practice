import cv2
import matplotlib.pyplot as plt
# face detection
#در این برنامه من از دوربین لپ تاپم عکس خودم رو دریافت میکنم و تشخیص چهره میدم

# نمایش عکس
def ishow(image):
    cv2.imshow("ax1",image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# با این دستور ویدیو را دریافت میکنیم. ویدیو فایلی است با یکسری عکس های پشت سر هم
cam=cv2.VideoCapture(0)

# این دستور دو خروجی دارد و خروجی دومش عکی است
# با این دستور یک فریم از ویدیو را از وب کم خود میگیریم
_ , img_webcam=cam.read()

img=img_webcam
gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#خوندن مدل تشخیص چهره
face_model=cv2.CascadeClassifier("data/haarcascade_frontalface_default.xml")
#خوندن مدل تشخیص چشم ه
eye_model=cv2.CascadeClassifier("data/haarcascade_eye.xml")

face=face_model.detectMultiScale(gray)
eye=eye_model.detectMultiScale(gray)

img2=img.copy()

#اندازه های مستطیل صورت 
x=face[0][0]
y=face[0][1]
x1=x + face[0][2]
y1=y + face[0][3]

#اندازه های مستطیل چشم  
xe1=eye[0][0]
ye1=eye[0][1]
xe2=xe1 + eye[0][2]
ye2=ye1 + eye[0][3]

xe3=eye[1][0]
ye3=eye[1][1]
xe4=xe3 + eye[1][2]
ye4=ye3 + eye[1][3]


#ساخت مستطیل صورت
out1=cv2.rectangle(img2,(x,y),(x1,y1),(0,255,0),3)

# ساخت مستطیل چشم ها
out1=cv2.rectangle(img2,(xe1,ye1),(xe2,ye2),(0,255,0),3)
out1=cv2.rectangle(img2,(xe3,ye3),(xe4,ye4),(0,255,0),3)

ishow(out1) 


