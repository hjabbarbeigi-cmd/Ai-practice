
#    من میخواهم یک فایل صوتی به ربات بدهم تا ان را تایپ کند
# با ای پی آی به پت جی پی تی وصل میشویم و سوال ما را پاسخ میدهد

import speech_recognition as sr

stt=sr.Recognizer()
seda=sr.AudioFile("data/n.wav")

with seda as source:
    audio=stt.record(source)
    
text = stt.recognize_google(audio)  # fa-IR برای فارسی
print(text)