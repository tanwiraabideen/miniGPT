from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread
import torch
import asyncio
import os

MAX_BATCH_WAIT = 0.05 # seconds
MAX_BATCH_SIZE = int(os.environ.get('MAX_BATCH_SIZE', 8))

model_name = "Qwen/Qwen2.5-1.5B-Instruct" # look at quantized version with vlmm OR gguf file

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16,
).to(device)

request_queue = asyncio.Queue(maxsize=500)

async def worker():
    while True:
        first = await request_queue.get() #Stores (prompt, future)
        batch = [first]
        while len(batch) < MAX_BATCH_SIZE:
            try:
                item = await asyncio.wait_for(request_queue.get(), timeout=MAX_BATCH_WAIT)
                batch.append(item)
            except asyncio.TimeoutError:
                break
        print(f"Length of batch: {len(batch)}")
        try:
            texts = [tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
            ) for (prompt, future) in batch]

            inputs = tokenizer(texts, return_tensors="pt", padding=True).to(device)

            input_length = inputs["input_ids"].shape[1] # gives us input length

            torch.cuda.reset_peak_memory_stats() # Remove on MPS
            outputs = await asyncio.to_thread(model.generate, **inputs, min_new_tokens=200, max_new_tokens=200)
            peak = torch.cuda.max_memory_allocated() / 1e9 # Remove on MPS
            print(f"Batch size {MAX_BATCH_SIZE} peak memory: {peak}GB")

            for i, (prompt, future) in enumerate(batch):
                new_tokens = outputs[i][input_length:]
                reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
                future.set_result(reply)
        except Exception as e:
            print(f"batch size is {len(batch)} FAILED: {type(e).__name__}: {e}")
            for (prompt, future) in batch:
                future.set_exception(e)

@asynccontextmanager
async def lifespan(app: FastAPI):
    worker_task = asyncio.create_task(worker())
    yield # Just seperates startup and ending tasks
    worker_task.cancel()
    await asyncio.gather(worker_task, return_exceptions=True)

app = FastAPI(lifespan=lifespan)

class GenerateRequest(BaseModel):
    prompt: str

@app.post("/generate")
async def generate_text(request: GenerateRequest):
    future = asyncio.get_event_loop().create_future()

    try:
        request_queue.put_nowait((request.prompt, future))
    except asyncio.QueueFull:
        raise HTTPException(status_code=503, detail="Server busy, try again later.")

    result = await future
    return {"reply" : result}