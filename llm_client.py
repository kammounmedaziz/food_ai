import requests
import json
import os
from dotenv import load_dotenv
import hashlib

load_dotenv()

class LLMClient:
    def __init__(self, base_url=None, model=None):
        self.base_url = base_url or os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1/chat/completions")
        self.model = model or os.getenv("LM_STUDIO_MODEL", "Qwen/Qwen1.5-7B-Instruct")
        self.cache = {}  # Simple in-memory cache

    def ask(self, prompt, max_tokens=400, temperature=0.7):
        # Create cache key from prompt
        cache_key = hashlib.md5(prompt.encode()).hexdigest()
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0
        }
        try:
            response = requests.post(self.base_url, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            result = data["choices"][0]["message"]["content"]
            self.cache[cache_key] = result  # Cache the result
            return result
        except requests.exceptions.Timeout:
            return "Error: Request timed out. Please check if LM Studio is running and the model is loaded. Try increasing the timeout or restarting LM Studio."
        except requests.exceptions.ConnectionError:
            return "Error: Cannot connect to LM Studio. Please ensure LM Studio server is running on localhost:1234."
        except requests.exceptions.RequestException as e:
            return f"Error communicating with LLM: {str(e)}"
        except (KeyError, IndexError) as e:
            return f"Error parsing LLM response: {str(e)}"