import os
from dotenv import load_dotenv
load_dotenv()

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

from pinecone import Pinecone
from llama_index.core import VectorStoreIndex, PromptTemplate, get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.vector_stores.pinecone import PineconeVectorStore
import gradio as gr

# --- Models ---
embed_model = CohereEmbedding(
    api_key=os.environ["COHERE_API_KEY"],
    model_name="embed-multilingual-v3.0",
    input_type="search_query",          # now we embed questions, not documents
)
llm = Cohere(api_key=os.environ["COHERE_API_KEY"], model="command-a-03-2025")

# --- Connect to the existing index (no re-embedding!) ---
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
vector_store = PineconeVectorStore(pinecone_index=pc.Index("agentic-docs"), namespace="docs")
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

# --- 1. Retrieve ---
retriever = index.as_retriever(similarity_top_k=5)

# --- 2. Postprocess ---
postprocessor = SimilarityPostprocessor(similarity_cutoff=0.3)

# --- 3. Synthesize ---
qa_prompt = PromptTemplate(
    "You answer questions about a software project, based only on documentation "
    "written by AI coding tools (Claude Code, Kiro).\n"
    "Context:\n{context_str}\n\n"
    "Rules: answer only from the context. If the answer is not in the context, say so. "
    "Answer in the same language as the question.\n"
    "Question: {query_str}\nAnswer: "
)
synthesizer = get_response_synthesizer(llm=llm, text_qa_template=qa_prompt)

query_engine = RetrieverQueryEngine(
    retriever=retriever,
    node_postprocessors=[postprocessor],
    response_synthesizer=synthesizer,
)

# --- Gradio chat ---
def chat(message, history):
    response = query_engine.query(message)
    sources = {
        f"{n.metadata.get('tool')} | {n.metadata.get('file_name')}"
        for n in response.source_nodes
    }
    if sources:
        return f"{response}\n\n📎 Sources:\n" + "\n".join(sorted(sources))
    return str(response)

gr.ChatInterface(fn=chat, title="Agentic Docs RAG").launch()