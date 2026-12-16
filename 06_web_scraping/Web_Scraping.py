
import requests
from bs4 import BeautifulSoup

# اینجا برنامه من میره به سایت و اطلاعاتی دریافت میکنه و برمیگردونه
# کتابخانه beautifulsoup

# URL دیوار 
URL = "https://divar.ir/s/tehran"

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0 Safari/537.36"
}

page = requests.get(URL, headers=headers)
print("Status:", page.status_code)

soup = BeautifulSoup(page.content, "html.parser")

articles = soup.find_all('article')
print("تعداد article:", len(articles))

for q in articles:
    x = q.find_all("div", class_="kt-post-card_description")
    for a in x:
        print(a.get_text(strip=True))