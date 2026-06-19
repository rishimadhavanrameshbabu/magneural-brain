import httpx
import os
import asyncio
from dotenv import load_dotenv

load_dotenv()

async def main():
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    prompt = "Respond ONLY with a JSON object."
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={"model": "llama-3.1-8b-instant",
                  "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 512,
                  "response_format": {"type": "json_object"}},
        )
        print("Status:", resp.status_code)
        print("Text:", resp.text)

asyncio.run(main())
