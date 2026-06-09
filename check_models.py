import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# List all available models
models = genai.list_models()

print("\n=== Available Gemini Models ===\n")
for model in models:
    print(f"Name: {model.name}")
    print(f"  Display: {model.display_name}")
    print(f"  Supported: generate_content={model.supported_generation_methods}\n")
