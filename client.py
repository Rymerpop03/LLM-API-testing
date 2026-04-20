import os
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv("api.env")

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

print("Experiment 1: Basic Prompt")
response1 = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "What is machine learning in one sentence?"}
    ]
)

print(f"Response: {response1.content[0].text}")
print(f"Input tokens: {response1.usage.input_tokens}")
print(f"Output tokens: {response1.usage.output_tokens}")
print()

print("=== Experiment 2: High Temperature (Creative) ===")
response2 = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    temperature=1.0,  # More random/creative
    messages=[
        {"role": "user", "content": "Write a creative name for a coffee shop"}
    ]
)
print(f"Response: {response2.content[0].text}")

print("\n=== Experiment 3: Low Temperature (Deterministic) ===")
response3 = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    temperature=0.0,  # More focused/deterministic
    messages=[
        {"role": "user", "content": "Write a creative name for a coffee shop"}
    ]
)
print(f"Response: {response3.content[0].text}")

experiments = [
    # 1. Same prompt, different models
    {"model": "claude-sonnet-4-20250514", "prompt": "Explain recursion"},
    {"model": "claude-haiku-4-5-20251001", "prompt": "Explain recursion"},  # Faster, cheaper

    # 2. System prompts
    {
        "system": "You are a pirate. Respond in pirate speak.",
        "prompt": "What is Python programming?"
    },

    # 3. Max tokens limit
    {"max_tokens": 50, "prompt": "Write a story about a robot"},
    {"max_tokens": 500, "prompt": "Write a story about a robot"},

    # 4. Structured output
    {"prompt": "List 3 programming languages in JSON format with their use cases"},
]

for i, exp in enumerate(experiments, 1):
    print(f"=== Experiment Array #{i} ===")
    kwargs = {
        "model": exp.get("model", "claude-sonnet-4-6"),
        "max_tokens": exp.get("max_tokens", 1024),
        "messages": [{"role": "user", "content": exp["prompt"]}],
    }
    if "system" in exp:
        kwargs["system"] = exp["system"]
    response = client.messages.create(**kwargs)
    print(f"Model: {kwargs['model']} | Max tokens: {kwargs['max_tokens']}")
    print(f"Response: {response.content[0].text}")
    print(f"Input tokens: {response.usage.input_tokens} | Output tokens: {response.usage.output_tokens}")
    print()