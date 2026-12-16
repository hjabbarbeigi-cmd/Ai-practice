import nltk

#یک جمله را می‌گیرد و آن را به کلمات جداگانه تقسیم می‌کند.
import nltk

# اطمینان از وجود منابع لازم (نسخه‌های جدید NLTK)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

sentence = "Hi, my name is Nima. I'm teaching."

tokens = nltk.word_tokenize(sentence)
print("Tokens:", tokens)

#  تقسیم به جمله‌ها
from nltk.tokenize import sent_tokenize
print("Sentences:", sent_tokenize(sentence))
