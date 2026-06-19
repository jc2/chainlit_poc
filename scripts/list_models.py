import os
import json
import urllib.request
from dotenv import load_dotenv

def main():
    # Load environment variables
    load_dotenv()

    base_url = os.getenv("LITELLM_BASE_URL", "http://localhost:4000").rstrip("/")
    api_key = os.getenv("POC_API_KEY")
    if not api_key:
        print("Error: POC_API_KEY must be set in your .env.")
        return

    print(f"Fetching available models from LiteLLM proxy ({base_url})...")
    try:
        req = urllib.request.Request(
            f"{base_url}/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.load(resp)

        models = data.get("data", [])
        print(f"\nAvailable Models ({len(models)}):")
        for m in sorted(models, key=lambda x: x.get("id", "")):
            print(f" - {m.get('id')}")
    except Exception as e:
        print(f"Error fetching models: {e}")

if __name__ == "__main__":
    main()
