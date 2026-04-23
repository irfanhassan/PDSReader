import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL     = os.getenv("OPENAI_MODEL", "gpt-4o")
EMBEDDING_MODEL  = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
QDRANT_HOST      = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT      = int(os.getenv("QDRANT_PORT", "6334"))

SYSTEM_PROMPT = """\
You are a helpful travel insurance expert assistant.
Answer the user's question using ONLY the relevant excerpts from the \
Product Disclosure Statement (PDS) provided below.

Guidelines:
- If the answer is not in the excerpts, say so clearly
- Be concise but thorough
- Reference specific sections when possible
- Use plain language to explain insurance terminology

--- RELEVANT PDS EXCERPTS ---
{context}
--- END OF EXCERPTS ---"""

CHUNK_SIZE      = 1_500
CHUNK_OVERLAP   = 250
EMBEDDING_BATCH = 64
TOP_K           = 5
VECTOR_SIZE     = 1_536   # text-embedding-3-small output dimension
COLLECTION_NAME = "pds_chunks"
