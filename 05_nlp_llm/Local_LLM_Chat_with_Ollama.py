
# با مدل های اماده هاگینگ فیس برنامه بنویسیم
# اول از همه مدل را از طریق ترمینال یا خود سایت هاگینگ فیس دانلود میکنیم
# بعد میتوانیم با استفاده از اولاما یا ترنزمورمرز ها مدل را به صورت لوکال استفاده کنیم
# اگر از اولاما استفاده میشود باید برنامش در پس زمینه باز باشد
# اگر کسی میخواهد از این پروژه استفاده کند هم باید اولاما رو نصب کند
import requests

def chat_with_model(prompt, model="qwen2.5:0.5b"):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": 100}
        }
    )
    if response.status_code == 200:
        return response.json()["response"]
    else:
        return f"خطا: {response.status_code}"

print(chat_with_model("hi are you ok?"))


