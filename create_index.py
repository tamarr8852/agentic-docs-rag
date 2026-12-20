import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

pc.create_index(
    name="agentic-docs",
    dimension=1024,      # הגודל של וקטור שמודל ה-embedding של Cohere מייצר
    metric="cosine",     # איך מודדים דמיון בין שני וקטורים
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)
print(pc.list_indexes())