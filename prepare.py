import os
from datetime import datetime
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader

load_dotenv()


def make_metadata(tool_name):
    # Returns a function that SimpleDirectoryReader calls for each file
    def get_meta(file_path):
        return {
            "tool": tool_name,
            "file_name": os.path.basename(file_path),
            "file_path": file_path,
            "last_modified": datetime.fromtimestamp(
                os.path.getmtime(file_path)
            ).isoformat(),
        }
    return get_meta


# --- Kiro ---
kiro_reader = SimpleDirectoryReader(
    input_dir="../streeng_kiro",
    required_exts=[".md"],
    file_metadata=make_metadata("kiro"),
)
kiro_docs = kiro_reader.load_data()

# --- Claude Code ---
claude_reader = SimpleDirectoryReader(
    input_dir="../libary_app",
    recursive=True,
    required_exts=[".md"],
    exclude_hidden=False,
    exclude=["venv/**", ".git/**", "**/.pytest_cache/**"],
    file_metadata=make_metadata("claude_code"),
)
claude_docs = claude_reader.load_data()

documents = kiro_docs + claude_docs
print(f"Kiro: {len(kiro_docs)}, Claude Code: {len(claude_docs)}, total: {len(documents)}")
for doc in documents:
    print(doc.metadata["tool"], "|", doc.metadata["file_name"])

# --- Chunking ---
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

md_parser = MarkdownNodeParser()
md_nodes = md_parser.get_nodes_from_documents(documents)

splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
nodes = splitter(md_nodes)

print(f"Sections: {len(md_nodes)}, final chunks: {len(nodes)}")
print("--- sample chunk ---")
print(nodes[5].metadata)
print(nodes[5].text[:300])

# --- Embedding ---
from llama_index.embeddings.cohere import CohereEmbedding

embed_model = CohereEmbedding(
    api_key=os.environ["COHERE_API_KEY"],
    model_name="embed-multilingual-v3.0",
    input_type="search_document",
)

# --- Indexing & saving to Pinecone ---
from pinecone import Pinecone
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core import VectorStoreIndex, StorageContext

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
pinecone_index = pc.Index("agentic-docs")

# Clear old vectors so re-running doesn't create duplicates
try:
    pinecone_index.delete(delete_all=True, namespace="docs")
except Exception:
    pass  # namespace doesn't exist yet on first run

vector_store = PineconeVectorStore(pinecone_index=pinecone_index, namespace="docs")
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex(
    nodes=nodes,
    storage_context=storage_context,
    embed_model=embed_model,
    show_progress=True,
)
print("Done! Vectors saved to Pinecone.")