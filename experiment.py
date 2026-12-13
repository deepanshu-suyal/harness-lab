
import os
import json
import time
from dotenv import load_dotenv
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

prompt = "Explain how a transformer works in simple language."


results = []

for temperature in [0, 1]:

    for run in range(1, 4):

        start = time.time()

        response = client.chat.completions.create(
            model="qwen2.5:1.5b",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature
        )

        latency = time.time() - start

        answer = response.choices[0].message.content

        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens

        results.append({
            "temperature": temperature,
            "run": run,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency": round(latency, 2),
            "response": answer
        })

        print(f"Temperature: {temperature}, Run: {run}")
        print(f"Input tokens: {input_tokens}")
        print(f"Output tokens: {output_tokens}")
        print(f"Latency: {latency:.2f} seconds")
        print("-" * 40)




# Save results in JSON file
with open("logs/exp1.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print("All results saved in logs/exp1.json")
