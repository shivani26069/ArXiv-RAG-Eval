import os
from dotenv import load_dotenv

load_dotenv()

qdrant_url = os.getenv("QDRANT_URL")
qdrant_key = os.getenv("QDRANT_API_KEY")
gemini_key = os.getenv("GEMINI_API_KEY")

print("Qdrant URL:", qdrant_url[:30] if qdrant_url else "MISSING")
print("Qdrant Key:", qdrant_key[:10] if qdrant_key else "MISSING")
print("Gemini Key:", gemini_key[:10] if gemini_key else "MISSING")