
# اینجا برنامه من میره به سایت و اطلاعاتی دریافت میکنه و برمیگردونه
# کتابخانه scrapy

from scrapy import Selector
import requests
from urllib.parse import urljoin

url = 'https://google.com/'

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0 Safari/537.36"
}

response = requests.get(url, headers=headers)
print("Status:", response.status_code)

q = response.content
sel = Selector(text=q)

# ✅ // به جای /
a = sel.xpath('//a/@href').extract()
print("تعداد لینک‌ها:", len(a))
print(a[:10])

# تبدیل به آدرس کامل
full_links = [urljoin(url, link) for link in a]
print(full_links[:10])
