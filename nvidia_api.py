import os
from pathlib import Path

import requests


NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"


def load_nvidia_api_key():
    api_key = os.environ.get("NVIDIA_API_KEY")
    if api_key:
        return api_key

    env_path = Path(__file__).with_name(".env")
    if not env_path.is_file():
        return None

    for line in env_path.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition("=")
        if not separator:
            continue
        if name.strip().removeprefix("export ").strip() == "NVIDIA_API_KEY":
            return value.strip().strip("\"'")
    return None


class NvidiaAPIConnector:
    def __init__(self, api_key=None):
        self.api_key = load_nvidia_api_key() if api_key is None else api_key

    @property
    def is_configured(self):
        return bool(self.api_key)

    def complete(self, prompt):
        response = requests.post(
            NVIDIA_API_URL,
            json={
                "model": NVIDIA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1024,
                "reasoning_effort": "none",
                "stream": False,
            },
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
            },
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
