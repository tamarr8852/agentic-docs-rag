import os
from dotenv import load_dotenv
load_dotenv()
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

from pinecone import Pinecone
from llama_index.core import VectorStoreIndex, PromptTemplate, get_response_synthesizer
from llama_index.core.workflow import Workflow, step, Event, StartEvent, StopEvent, Context
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.vector_stores.pinecone import PineconeVectorStore
import gradio as gr

MIN_SCORE = 0.45
MAX_ATTEMPTS = 2


class QueryEvent(Event):
    query: str

class RetrievedEvent(Event):
    query: str
    nodes: list

class RetryEvent(Event):
    query: str

class ContextReadyEvent(Event):
    nodes: list


class RAGWorkflow(Workflow):
    def __init__(self, retriever, llm, synthesizer, **kwargs):
        super().__init__(**kwargs)
        self.retriever = retriever
        self.llm = llm
        self.synthesizer = synthesizer

    @step
    async def validate_query(self, ctx: Context, ev: StartEvent) -> QueryEvent | StopEvent:
        question = (ev.get("question") or "").strip()
        if len(question) < 3:
            return StopEvent(result="Please write a question (at least a few words).")
        await ctx.store.set("question", question)
        await ctx.store.set("attempts", 0)
        return QueryEvent(query=question)

    @step
    async def retrieve(self, ctx: Context, ev: QueryEvent) -> RetrievedEvent:
        attempts = await ctx.store.get("attempts") + 1
        await ctx.store.set("attempts", attempts)
        nodes = await self.retriever.aretrieve(ev.query)
        return RetrievedEvent(query=ev.query, nodes=nodes)

    @step
    async def evaluate(self, ctx: Context, ev: RetrievedEvent) -> ContextReadyEvent | RetryEvent | StopEvent:
        print(f"[evaluate] query='{ev.query}' scores={[round(n.score or 0, 3) for n in ev.nodes]}")
        good = [n for n in ev.nodes if (n.score or 0) >= MIN_SCORE]
        if good:
            return ContextReadyEvent(nodes=good)
        if await ctx.store.get("attempts") < MAX_ATTEMPTS:
            return RetryEvent(query=ev.query)
        return StopEvent(result="I couldn't find relevant information in the documentation.")

    @step
    async def rewrite_query(self, ctx: Context, ev: RetryEvent) -> QueryEvent:
        rewrite_prompt = PromptTemplate(
            "The following search query found no relevant results in a software project's "
            "documentation. Rewrite it using different keywords or phrasing. "
            "Return only the new query, nothing else.\n"
            "Original query: {query}"
        )
        new_query = (await self.llm.apredict(rewrite_prompt, query=ev.query)).strip()
        print(f"[rewrite_query] '{ev.query}' -> '{new_query}'")
        return QueryEvent(query=new_query)

    @step
    async def synthesize(self, ctx: Context, ev: ContextReadyEvent) -> StopEvent:
        question = await ctx.store.get("question")
        response = await self.synthesizer.asynthesize(question, ev.nodes)
        sources = sorted({f"{n.metadata.get('tool')} | {n.metadata.get('file_name')}" for n in ev.nodes})
        return StopEvent(result=f"{response}\n\n📎 Sources:\n" + "\n".join(sources))


embed_model = CohereEmbedding(
    api_key=os.environ["COHERE_API_KEY"],
    model_name="embed-multilingual-v3.0",
    input_type="search_query",
)
llm = Cohere(api_key=os.environ["COHERE_API_KEY"], model="command-a-03-2025")

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
vector_store = PineconeVectorStore(pinecone_index=pc.Index("agentic-docs"), namespace="docs")
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

qa_prompt = PromptTemplate(
    "You answer questions about a software project, based only on documentation "
    "written by AI coding tools (Claude Code, Kiro).\n"
    "Context:\n{context_str}\n\n"
    "Rules: answer only from the context. If the answer is not in the context, say so. "
    "Answer in the same language as the question - if the question is in Hebrew, answer in Hebrew.\n"
    "Question: {query_str}\nAnswer: "
)

workflow = RAGWorkflow(
    retriever=index.as_retriever(similarity_top_k=5),
    llm=llm,
    synthesizer=get_response_synthesizer(llm=llm, text_qa_template=qa_prompt),
    timeout=60,
)


async def chat(message, history):
    return await workflow.run(question=message)

gr.ChatInterface(fn=chat, title="Agentic Docs RAG - Workflow").launch()