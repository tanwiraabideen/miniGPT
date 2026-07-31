from time import perf_counter
import requests

prompt = "When did humans first reached the moon?"

start = perf_counter()
time_recieved = None
total_response_time = None

res = requests.post("http://127.0.0.1:8000/generate", json={"prompt": prompt}, stream=True)

for chunk in res.iter_content():
    if not time_recieved:
        time_recieved = perf_counter()

total_response_time = perf_counter() - start

print("After stage 2: Streaming")
print(f"Prompt: {prompt}")

print(f"Time taken to recieve the first token: {time_recieved - start}")
print(f"Time taken for full response: {total_response_time}")