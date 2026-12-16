import pyaudio
import numpy as np
import matplotlib.pyplot as plt
# یک فریم از صدا را از میکروفون میگیریم. یک فریم یعنی یک ثانیه
# صدا را در نمودار نشان میدهیم

# ساخت یک شی برای کار با صدا
p = pyaudio.PyAudio()

# مقادیر مشخصی دارد که باید از بین اونها عدد برداریم 
chank=512

stream = p.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=16000,
    input=True,
    frames_per_buffer=chank
)

# خوندن از میکروفون
a=stream.read(chank)
print(a)

# تبدیل فرمت فایل صوتی به فایلی که بتوانیم در کامپیتور بخوانیم
data=np.fromstring(a,dtype=np.int16)
print(data)

plt.close()
plt.plot(data)
plt.show()

