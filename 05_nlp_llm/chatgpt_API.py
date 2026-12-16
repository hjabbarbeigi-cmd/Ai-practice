# وصل شدن به ای پی آی جت جی پی تی

from openai import OpenAI

client = OpenAI(api_key="your ai ip")

question = input("سؤالت را بنویس: ")

response = client.responses.create(
    model="gpt-5.4",
    input=question
)

print("جواب:")
print(response.output_text)

