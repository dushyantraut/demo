import os
import time
from openai import OpenAI
from statistics import mean

# Initialize the OpenAI client with your API key from the environment variable
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def generate_unique_prompt(call_number, model_name):
    """Generate a unique prompt for each call to avoid caching."""
    base_prompt = "Summarize the key differences between GPT-4.1-mini and GPT-4.1-nano."
    unique_suffix = f" Request ID: {call_number}-{model_name}-{int(time.time() * 1000) % 100000}"
    return base_prompt + " " + unique_suffix

def make_api_call(model_name, call_number):
    """Make an API call and measure its latency."""
    # Generate unique prompt for each call to avoid caching
    user_prompt = generate_unique_prompt(call_number, model_name)
    
    start_time = time.perf_counter()
    
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that provides clear and concise summaries."},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=200,
        temperature=0.2,
    )
    
    end_time = time.perf_counter()
    latency = end_time - start_time
    
    return latency, response.choices[0].message.content

def test_model(model_name, num_calls=10):
    """Test a model with multiple calls and return latency statistics."""
    print(f"\n{'='*60}")
    print(f"Testing {model_name} ({num_calls} calls)")
    print(f"{'='*60}")
    
    latencies = []
    
    for i in range(1, num_calls + 1):
        print(f"Call {i}/{num_calls}...", end=" ", flush=True)
        latency, _ = make_api_call(model_name, i)
        latencies.append(latency)
        print(f"Latency: {latency:.3f}s")
    
    avg_latency = mean(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)
    
    print(f"\n{model_name} Statistics:")
    print(f"  Average latency: {avg_latency:.3f}s")
    print(f"  Min latency: {min_latency:.3f}s")
    print(f"  Max latency: {max_latency:.3f}s")
    print(f"  All latencies: {[f'{l:.3f}s' for l in latencies]}")
    
    return latencies, avg_latency, min_latency, max_latency

# Test both models
print("Starting latency comparison between GPT-4.1-nano and GPT-4.1-mini")
print("="*60)

# Test gpt-4.1-nano
nano_latencies, nano_avg, nano_min, nano_max = test_model("gpt-4.1-nano", 10)

# Test gpt-4.1-mini
mini_latencies, mini_avg, mini_min, mini_max = test_model("gpt-4.1-mini", 10)

# Compare models
print(f"\n{'='*60}")
print("LATENCY COMPARISON RESULTS")
print(f"{'='*60}")

print(f"\nGPT-4.1-nano:")
print(f"  Average latency: {nano_avg:.3f}s")
print(f"  Min latency: {nano_min:.3f}s")
print(f"  Max latency: {nano_max:.3f}s")

print(f"\nGPT-4.1-mini:")
print(f"  Average latency: {mini_avg:.3f}s")
print(f"  Min latency: {mini_min:.3f}s")
print(f"  Max latency: {mini_max:.3f}s")

# Determine winner
print(f"\n{'='*60}")
print("WINNER ANALYSIS")
print(f"{'='*60}")

if nano_avg < mini_avg:
    faster_model = "GPT-4.1-nano"
    slower_model = "GPT-4.1-mini"
    speed_diff = mini_avg - nano_avg
    speed_improvement = ((mini_avg - nano_avg) / mini_avg) * 100
else:
    faster_model = "GPT-4.1-mini"
    slower_model = "GPT-4.1-nano"
    speed_diff = nano_avg - mini_avg
    speed_improvement = ((nano_avg - mini_avg) / nano_avg) * 100

print(f"\n✓ Faster model: {faster_model}")
print(f"  Average latency: {min(nano_avg, mini_avg):.3f}s")
print(f"\n✗ Slower model: {slower_model}")
print(f"  Average latency: {max(nano_avg, mini_avg):.3f}s")
print(f"\n📊 Performance difference:")
print(f"  {faster_model} is {speed_diff:.3f}s faster ({speed_improvement:.1f}% improvement)")

print(f"\n{'='*60}")
print("CONCLUSION")
print(f"{'='*60}")
print(f"In terms of latency, {faster_model} performs better with an average latency of {min(nano_avg, mini_avg):.3f}s")
print(f"compared to {slower_model}'s average latency of {max(nano_avg, mini_avg):.3f}s.")
