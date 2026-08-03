
import asyncio
from httpx import AsyncClient
import time
import statistics
import os


prompt = "What is the largest ocean?"
num_requests = 400
request_times = []

failed_count = 0
rejected_count = 0

mean_latencies = []
median_latencies = []
throughputs = []

client = AsyncClient(timeout=8000)

async def fire_single(p):
    try:
        global failed_count
        global rejected_count
        start = time.perf_counter()
        res = await client.post("http://127.0.0.1:8000/generate", json={"prompt": p})
        elapsed = time.perf_counter() - start
        if res.status_code == 503:
            rejected_count += 1
            return "Request Rejected (503)"
        request_times.append(elapsed)
        return res.json()
    except Exception as e:
        failed_count += 1
        return f"Error: {e}"


async def test_concurrency():
    #Warm up requests
    res = await asyncio.gather(*[client.post("http://127.0.0.1:8000/generate", json={"prompt": prompt}) for _ in range(10)])
    print("warmup request successful")

    tasks = [fire_single(prompt) for i in range(num_requests)]
    start = time.perf_counter()
    results = await asyncio.gather(*tasks)
    total_elapsed = time.perf_counter() - start
    '''
    for reply in results:
        print(f"Prompt: {prompt}. Reply: {reply}")
    '''
    request_times.sort()
    
    latency_mean = sum(request_times) / len(request_times)
    latency_median = statistics.median(request_times)

    mean_latencies.append(latency_mean)
    median_latencies.append(latency_median)

    throughput = len(request_times) /total_elapsed
    throughputs.append(throughput)

    print(f"Batch size is {int(os.environ.get('MAX_BATCH_SIZE', 8))}.")

    print(f"Succesful:Rejected is {len(request_times)}:{rejected_count}")
    print(f"{failed_count} requests failed completely.")

    tokens_per_sec = len(request_times) * 200 / total_elapsed
    print(f"TOKENS/SEC: {tokens_per_sec}")

    print("LATENCY: ")
    print(f"Mean: {latency_mean}          Median: {latency_median}")

    print(f"THROUGHPUT: {throughput}") # Whenever measuring throughput, ensure that there are no rejections so make queue big enough



asyncio.run(test_concurrency())
