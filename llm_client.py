import requests
import json
import os
from dotenv import load_dotenv
import hashlib
import base64
from io import BytesIO
import time

load_dotenv()

class LLMClient:
    def __init__(self, base_url=None, model=None):
        self.api_key = os.getenv("OPENROUTER_API_KEY", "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")
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.model = model or "mistralai/mistral-small-3.1-24b-instruct:free"
        self.cache = {}  # Simple in-memory cache

    def _retry_on_rate_limit(self, func, *args, **kwargs):
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt  # Exponential backoff
                        print(f"Rate limited, retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                        continue
                raise e

    def ask(self, prompt, max_tokens=400, temperature=0.7):
        # Create cache key from prompt
        cache_key = hashlib.md5(prompt.encode()).hexdigest()
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        def _call():
            response = requests.post(
                url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                data=json.dumps({
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                })
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        
        try:
            result = self._retry_on_rate_limit(_call)
            self.cache[cache_key] = result  # Cache the result
            return result
        except Exception as e:
            return f"Error communicating with LLM: {str(e)}"

    def ask_with_image(self, prompt, image, max_tokens=400, temperature=0.7):
        # Convert PIL image to base64
        if hasattr(image, 'convert'):  # PIL Image
            buffered = BytesIO()
            image.convert('RGB').save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
        else:
            img_str = image  # Assume already base64

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}
                    }
                ]
            }
        ]

        def _call():
            response = requests.post(
                url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                data=json.dumps({
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                })
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]

        try:
            result = self._retry_on_rate_limit(_call)
            return result
        except Exception as e:
            return f"Error communicating with LLM: {str(e)}"