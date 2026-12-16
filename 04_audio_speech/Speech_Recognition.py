#  من میخواهم با استفاده از میکروفون حرف بزنم و ربات ان را تبدیل به متن کند

import speech_recognition as sr
from openai import OpenAI


stt=sr.Recognizer()

with sr.Microphone() as source:
    stt.pause_threshold=10
    print("لطفا صحبت کنید")
    audio = stt.listen(source)
    try:
        text = stt.recognize_google(audio)
        print("شما گفتید: " + text)
    except sr.UnknownValueError:
        print("متاسفم، متوجه نشدم.")
    except sr.RequestError as e:
        print("خطا در سرویس تشخیص گفتار; {0}".format(e))





client = OpenAI(api_key="your api")

question = input("سؤالت را بنویس: ")

response = client.responses.create(
    model="gpt-5.4",
    input=text
)

print("جواب:")
print(response.output_text)