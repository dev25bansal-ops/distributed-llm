"""Send a real request to the running demo API using the bundled Python SDK."""

import os

from distllm.sdk import DistLLMClientSync


def main() -> None:
    key = os.environ.get("API_KEY")
    if not key:
        raise SystemExit("Set API_KEY to the key used by the demo server.")
    with DistLLMClientSync(
        base_url=os.environ.get("DISTLLM_BASE_URL", "http://127.0.0.1:8000"),
        api_key=key,
    ) as client:
        for text in client.chat_completions_stream(
            model="roneneldan/TinyStories-1M",
            messages=[{"role": "user", "content": "Once upon a time"}],
            temperature=0, top_p=1, max_tokens=32,
        ):
            print(text, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
