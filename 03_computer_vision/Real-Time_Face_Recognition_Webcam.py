import face_recognition as fr
import cv2
import numpy as np
# میخواهیم با این ابزار تشخیص دهیم که این صورت برای کیه؟
# شناسایی چهره و مصلا پروژه مثل باز شدن در توسط چهره شما
# مدل عکس چهره ای که قبلا دیده را با چهره ای که الان در دوربین میبیند مقایسه میکند


def ishow(image):
    cv2.imshow("ax1",image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    

cap=cv2.VideoCapture(0)

im_sydney= fr.load_image_file('data/sydney_sweeney.jpg')
sydney=fr.face_encodings(im_sydney)[0]

im_Leonardo= fr.load_image_file('data/Leonardo_Dicaprio.jpg')
leonardo=fr.face_encodings(im_Leonardo)[0]


while True:
    
    _,img=cap.read()

    # چون مدل تشخیص جهره ما انتطار عکسی به صورت آر جی بی را دارد اینجا تبدیل میکنیم
    # اما چون میخواهیم عکس را در سی وی تو نمایش بدهیم پس فرمت بی جی آر را هم میخواهیم
    # بخاطر همین دوتا متغیر ایجاد میکنیم
    img2=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    
    # داخل تصویر RGB بگرد و محل صورت‌ها را پیدا کن.
    locate=fr.face_locations(img2)

    # اگر صورتی پیدا شد این کار ها رو بکن. برای جلوگیری از خطا
    if len(locate)>0:
        
        img=cv2.rectangle(img,(locate[0][3],locate[0][0]),(locate[0][1],locate[0][2]),[0,255,0],3)
        # گرفتن مختصات چهره
        encode=fr.face_encodings(img2)
        
        # مقایسه تصویر و چهره در دوربین
        result=fr.compare_faces([sydney,leonardo],encode[0])

        print(result)

        if result[0]==True:

            cv2.putText(img,"Sydney Sweeney",(locate[0][3]+6,locate[0][0]-6),cv2.FONT_HERSHEY_COMPLEX,1.0,(0,255,1),1)

        elif result[1]==True:

            cv2.putText(img,"Leonardo DiCaprio",(locate[0][3]+6,locate[0][0]-6),cv2.FONT_HERSHEY_COMPLEX,1.0,(255,0,0),1)

        else:
            cv2.putText(img,"",(locate[0][3]+6,locate[0][0]-6),cv2.FONT_HERSHEY_COMPLEX,1.0,(0,0,255),1)

        
        cv2.imshow('image',img)
 
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
