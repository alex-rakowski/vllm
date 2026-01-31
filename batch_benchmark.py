import asyncio
import time
import aiohttp
import argparse
from typing import List

import random

async def send_request(session, url, model, request_id, input_len):
    # Generate a random prompt of roughly input_len tokens (words for simplicity)
    prompt = " ".join(["hello"] * input_len) + f" (Request {request_id})"
    
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 128,
        "stream": True
    }
    
    start_time = time.monotonic()
    ttft = None
    
    try:
        async with session.post(f"{url}/v1/completions", json=payload) as response:

            if response.status != 200:
                print(f"Request {request_id} failed with status {response.status}")
                return None
            
            async for line in response.content:
                if ttft is None:
                    ttft = time.monotonic() - start_time
                # We don't need to read the whole response for TTFT
                break
            
            return {
                "id": request_id,
                "ttft": ttft,
                "total_time": time.monotonic() - start_time
            }
    except Exception as e:
        print(f"Request {request_id} encountered an error: {e}")
        return None

async def run_benchmark(url, model, batch_size, delay, input_len, variable=False):
    print(f"Sending {batch_size} requests to {url} (model: {model})")
    print(f"  Input length: ~{input_len} tokens")
    print(f"  Inter-request delay: {delay*1000:.0f}ms")
    
    async with aiohttp.ClientSession() as session:
        tasks = []
        for i in range(batch_size):
            tasks.append(send_request(session, url, model, i, input_len))
            if i < batch_size - 1 and delay > 0:
                # If variable mode, sleep for a random time between 0.1x and 1.9x the delay,
                # maintaining the same average rate but adding jitter.
                this_delay = delay * random.uniform(0.1, 1.9) if variable else delay
                await asyncio.sleep(this_delay)
        results = await asyncio.gather(*tasks)
    
    results = [r for r in results if r is not None]

    if not results:
        print("No successful requests.")
        return

    ttfts = [r['ttft'] for r in results]
    avg_ttft = sum(ttfts) / len(ttfts)
    max_ttft = max(ttfts)
    min_ttft = min(ttfts)
    spread = max_ttft - min_ttft

    print("\nResults:")
    for r in sorted(results, key=lambda x: x['id']):
        print(f"  Request {r['id']}: TTFT = {r['ttft']*1000:.2f} ms")
    
    print(f"\nSummary:")
    print(f"  Min TTFT:    {min_ttft*1000:.2f} ms")
    print(f"  Max TTFT:    {max_ttft*1000:.2f} ms")
    print(f"  Average TTFT: {avg_ttft*1000:.2f} ms")
    print(f"  TTFT Spread: {spread*1000:.2f} ms")
    
    if spread < 0.05: # Less than 50ms spread usually implies they were in the same batch
        print("\nNote: The low TTFT spread suggests the requests were likely processed in the same batch.")
    else:
        print("\nNote: The TTFT spread suggests requests might have been processed in different steps.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--delay", type=float, default=0.1, help="Average delay between requests in seconds")
    parser.add_argument("--variable", action="store_true", help="Add jitter to delays to simulate variable traffic")
    args = parser.parse_args()
    
    asyncio.run(run_benchmark(args.url, args.model, args.batch_size, args.delay, args.input_len, args.variable))

