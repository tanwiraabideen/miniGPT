# Introduction

miniGPT is a self-hosted LLM inference server built as a systems project. Starting from a single model call, it adds streaming, async queuing, and static batching, with each step benchmarked against the last. Batching alone improved throughput roughly 48x over serving requests one at a time on a single GPU.

## Stage 1: Serial requests

In stage one, we wrapped HuggingFace's 1.5B parameter model in a web API, so we can make requests to our system. One request handled from start to finish before even looking at the next one, making it quite slow.

## Stage 2: Streaming

Implemented streaming where the tokens are sent back to the user as they are generated. Although this still means the total time for the request to be serviced is the same, the time for the user to actually get something back is much less, improving user experience.

## Stage 3: Concurrency with queue

Split our systems into two main parts:

- First part takes in the request and puts it on the queue.
- Second part handles the actual model's reply generation.

So now, multiple requests can be handled simultaneously. When there are multiple requests on the queue, the GPU is almost always busy and never sitting idle because it doesn't have to wait for the requests to be prepared, as the first part handles that.

Implemented a queue with a maximum length so that we don't run out of memory, after the queue is full requests are rejected with an appropriate response.

Baseline numbers before batching:

- Latency - 983.4s
- Throughput - 0.221 requests/s (~42 tokens/s)

## Stage 4: Static batching

Implemented batching and measured performance metrics based on constant maximum batch size. 

## Metrics

For all measurements, I fired a constant number of requests, 400 for batching, and ensured queue size was big enough so all requests are accepted. I went up to a maximum batch size of 64, so 400 requests is enough to get a reliable reading. I also sent a warmup batch of requests that I threw out in each run to ensure that the first batch of the 400 requests aren't contaminated by slower warmup times.

All measurements that I've stated here were taken on the same GPU.

Below are the results of batching with different maximum batch sizes. (Size 1 is equivalent to no batching)

![Metrics](images/batching_sweep.png)

You can see clearly latency and throughput improves as batch size increases because with a fixed burst, larger batches clear the queue in fewer sequential passes, so queue wait drops.

Initially, I was running the model on a mac and the throughput graph plateued early on. This is because as batch size increases, memory usage increases because the KV-cache increases. This was causing my mac to run low memory so there was a lot of swapping between memory and disk, so I switched to a rented cloud GPU with 24GB VRAM.

## Stage 5: Continous batching and bringing back streaming

(Not completed yet)