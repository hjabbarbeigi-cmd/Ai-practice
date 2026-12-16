import cv2
import matplotlib.pyplot as plt
import pyautogui as robot

# اینجا ما محدوده ای را درنظر میگیریم و اگر صورت ما از این محدوده تکان بخورد 
# موس هم به همان جهت سر ما تکان میخورد



cam=cv2.VideoCapture(0)
face_model=cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_model=cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
loop=True
while loop:
    
    _ , img=cam.read()
    
    # آینه کردن ویدیو که چپ و راست رو درست نشون بده
    # عدد یک یعنی تصویر را افقی برگردان
    img=cv2.flip(img,1)
    
    
    gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face=face_model.detectMultiScale(gray)
    
    # اگر صورتی پیدا کردی این کار ها رو انجام بده. برای جلوگیری از خطا دادن
    if (len(face)>0):
        # اندازه مستطیل چهره
        x=face[0][0]
        y=face[0][1]
        x1=x+face[0][2]
        y1=y+face[0][3]
        gray_face=gray[y:y1,x:x1]
        
        # پیدا کردن چشم ها فقط در محدوده صورت
        # چشم اگر کمتر از سی پیکسل بود چشم در نظر نگیرش
        eye=eye_model.detectMultiScale(gray_face, minSize=(30,30),scaleFactor=1.1, minNeighbors=5)
        img2=img.copy()

    
        # ساخت مستطیل چهره 
        out1=cv2.rectangle(img2,(x,y),(x1,y1),(0,255,0),3)
        
        
        # اگر من از مستطیلی که کشیدم صورتم خارج بشه رنگش عوض میشه و موس تکان میخورد
        white=(255,255,255)
        red=(0,0,255)
        rang=white

        # موقعیت اصلی موس
        mous_x=robot.position().x
        mous_y=robot.position().y

        # اگر بالای صورت از محدوده نود بالا تر رفت
        if y < 90:
            rang=red
            mous_y=mous_y - 20
            robot.moveTo(mous_x,mous_y,0.2)

        if y1 > 450:
            rang=red
            mous_y=mous_y + 20
            robot.moveTo(mous_x,mous_y,0.2)

        if x < 300:
            rang=red
            mous_x=mous_x - 20
            robot.moveTo(mous_x,mous_y,0.2)

        if x1 > 600:
            rang=red
            mous_x=mous_x + 20
            robot.moveTo(mous_x,mous_y,0.2)
                
        # مشخص کردن محدوده صورت و تکون دادن موس
        out1=cv2.rectangle(img2,(300,90),(600,450),rang,3)

            
        # ساخت مستطیل چشم
        i=0
        for (xe,ye,w,h) in eye:
            i+=1
            cv2.rectangle(img2, (xe+x,ye+y),(xe+x+w,ye+h+y),(0,0,255),3)
            if i==2:
                break
        
        cv2.imshow("hanie",out1)

    # خارج شدن از برنامه
    # به برنامه میگوییم یک  میلی ثانیه صبر کن و اگر کاربر کلید کیو را بزند دستورات اجرا میشود
    if cv2.waitKey(1) == ord('q'):
        loop=False
        cv2.destroyAllWindows()
        cam.release()
        break





