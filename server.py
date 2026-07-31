from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread
import torch
import asyncio

model_name = "Qwen/Qwen2.5-1.5B-Instruct" # look at quantized version with vlmm OR gguf file

device = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16,
).to(device)

@asynccontextmanager
async def lifespan(app: FastAPI):
    workers = [asyncio.create_task(worker()) for i in range(3)]
    yield # Just seperates startup and ending tasks
    for w in workers:
        w.cancel()
    await asyncio.gather(*workers, return_exceptions=True)

app = FastAPI(lifespan=lifespan)

request_queue = asyncio.Queue(maxsize=70)

async def worker():
    while True:
        (prompt, future) = await request_queue.get()
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(device)

        outputs = await asyncio.to_thread(model.generate, **inputs, min_new_tokens=200, max_new_tokens=200)
        reply = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        )
        future.set_result(reply)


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