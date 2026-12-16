import pyaudio
import numpy as np
import matplotlib.pyplot as plt
import wave
# چند ثانیه از صدا را از میکروفون میگیریم
# صدای خودمان را در اخر میشنویم
# حذف نویز
# سری فوریه در ریاضیات


p = pyaudio.PyAudio()
chank=1024

stream = p.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=16000,
    input=True,
    frames_per_buffer=chank
)

data2=np.array([])
frames=[]
for i in range(1,50):
    a=stream.read(chank)
    frames.append(a)
    data=np.frombuffer(a,dtype=np.int16)
    data2=np.append(data2,data)




# حذف نویز در صدا
m=data2.size
for i in range (m):
    if data2[i] <= 100 and data2[i]>=0:
        data2[i]=0

# با این ابزار میتونیم طیف سیگنال و فرکانس رو ببینیم
plt.close()
plt.specgram(data2)
plt.show()



# سری فوریه
tpCount = len(data2)
values = np.arange(int(tpCount / 2))
timePeriod = tpCount / 16000   
frequencies = values / timePeriod   
fft=np.fft.fft(data2)
# قدر مطلق برای حذف منفی ها
fft=abs(fft)
frequencies = np.fft.rfftfreq(len(data2), 1/16000)



stream.stop_stream()
stream.close()
p.terminate()

plt.close()
plt.plot(fft)
plt.show()
