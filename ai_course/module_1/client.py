import os
import time
import json
from typing import List, Dict, Generator
import requests


class LLMClient:
    """Simple client for interacting with LocalAI's API with streaming support"""

    def __init__(self, api_base: str = "http://localhost:8080/v1"):
        self.api_base = api_base
        self.headers = {"Content-Type": "application/json"}

    def list_models(self) -> List[Dict]:
        """List available models"""
        response = requests.get(f"{self.api_base}/models")
        return response.json()

    def _format_phi_messages(self, messages: List[Dict]) -> str:
        """Format messages for Phi model's expected input format"""
        system_msg = next((msg for msg in messages if msg["role"] == "system"), None)
        user_msg = next((msg for msg in messages if msg["role"] == "user"), None)

        system_content = system_msg['content'] if system_msg else "You are a helpful assistant."
        user_content = user_msg['content'] if user_msg else ""

        return f"<|system|>{system_content}<|end|><|user|>{user_content}<|end|><|assistant|>"

    def chat_streaming(
        self,
        messages: List[Dict],
        model: str = "phi-3.5-mini-instruct",
    ) -> Generator[str, None, None]:
        """Send a streaming chat completion request"""
        formatted_prompt = self._format_phi_messages(messages)

        data = {
            "prompt": formatted_prompt,
            "model": model,
            "stream": True,
            "top_p": 0.1,
            "temperature": 0.3,
            "stop": ["<|endoftext|>", "<|end|>"],
            "max_tokens": 1024,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        }

        try:
            with requests.post(f"{self.api_base}/completions", headers=self.headers, json=data, stream=True) as response:
                if response.status_code != 200:
                    raise Exception(f"API Error {response.status_code}: {response.text}")

                for line in response.iter_lines():
                    if line:
                        line = line.decode('utf-8')
                        if line.startswith("data: "):
                            line = line[6:]

                            if line == "[DONE]":
                                continue

                            try:
                                chunk = json.loads(line)
                                if chunk.get("choices") and chunk["choices"][0].get("text"):
                                    yield chunk["choices"][0]["text"]
                            except json.JSONDecodeError as e:
                                print(f"Warning: Failed to parse JSON chunk: {line}")
                                continue
        except requests.RequestException as e:
            raise Exception(f"Request failed: {str(e)}")


def demonstrate_capabilities():
    """Show basic capabilities of the LLM with streaming responses"""
    llm = LLMClient(os.getenv("LLM_API_BASE", "http://localhost:8080/v1"))

    print("\nAvailable Models:")
    try:
        models = llm.list_models()
        print(json.dumps(models, indent=2))
    except Exception as e:
        print(f"Error listing models: {e}")

    examples = [
        {
            "title": "DevOps Explanation",
            "messages": [
                {
                    "role": "user",
                    "content": "What is DevOps in one sentence?",
                },
            ],
        },
    ]

    for example in examples:
        print(f"\nExample: {example['title']}")
        print("Response:")

        for token in llm.chat_streaming(example["messages"]):
            end_char = "\n" if token == " " else ""
            print(token, end=end_char, flush=True)


if __name__ == "__main__":
    print("🤖 LocalAI Streaming Client Demo")
    print("Testing connection to LocalAI and demonstrating basic capabilities...")
    demonstrate_capabilities()
