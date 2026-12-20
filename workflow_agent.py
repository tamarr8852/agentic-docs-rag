import os
import json
from datetime import datetime
from typing import Literal, Optional
from dotenv import load_dotenv
load_dotenv()
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

from pydantic import BaseModel, Field
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex, PromptTemplate, get_response_synthesizer
from llama_index.core.workflow import Workflow, step, Event, StartEvent, StopEvent, Context
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import ToolMetadata
from llama_index.core.program import LLMTextCompletionProgram
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.vector_stores.pinecone import PineconeVectorStore
import gradio as gr

MIN_SCORE = 0.45
MAX_ATTEMPTS = 2

with open("data/extracted.json", encoding="utf-8") as f:
    DATA = json.load(f)


# ---------- Router choices ----------
ROUTE_CHOICES = [
    ToolMetadata(
        name="semantic",
        description=(
            "Specific questions about one topic or fact, answered by searching text. "
            "Examples: 'how do I run the project', 'what framework does the client use', "
            "'what is the fines calculation'."
        ),
    ),
    ToolMetadata(
        name="structured",
        description=(
            "Questions that need a COMPLETE LIST, the LATEST / CURRENT status, a TIME filter, "
            "or counting across documents, over decisions, rules or warnings. "
            "Examples: 'list all technical decisions', 'what is the current main color', "
            "'what was marked sensitive in the last week', 'which constraint repeats in several documents'."
        ),
    ),
]


# ---------- Structured query schema ----------
class StructuredQuery(BaseModel):
    item_types: list[Literal["decisions", "rules", "warnings"]] = Field(
        description="Which item types are relevant to the question"
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Keywords to match, give each keyword in BOTH Hebrew and English. Empty list = no keyword filter",
    )
    status: Literal["active", "superseded", "any"] = Field(
        "any", description="'active' for current/latest questions, otherwise 'any'"
    )
    tool: Optional[Literal["kiro", "claude_code"]] = Field(None, description="Only if the question names a tool")
    since_days: Optional[int] = Field(None, description="Only if the question has a time limit, e.g. last week = 7")


def run_structured_query(q: StructuredQuery):
    now = datetime.now()
    results = []
    for kind in q.item_types or ["decisions", "rules", "warnings"]:
        for item in DATA["items"][kind]:
            if kind == "decisions" and q.status != "any" and item.get("status") != q.status:
                continue
            if q.tool and item["source"]["tool"] != q.tool:
                continue
            if q.since_days is not None:
                observed = datetime.fromisoformat(item["observed_at"])
                if (now - observed).days > q.since_days:
                    continue
            if q.keywords:
                text = json.dumps(item, ensure_ascii=False).lower()
                if not any(k.lower() in text for k in q.keywords):
                    continue
            results.append({"type": kind, **item})
    return results


# ---------- Events ----------
class RouteEvent(Event):
    query: str

class QueryEvent(Event):
    query: str

class RetrievedEvent(Event):
    query: str
    nodes: list

class RetryEvent(Event):
    query: str

class ContextReadyEvent(Event):
    nodes: list

class StructuredQueryEvent(Event):
    question: str

class StructuredResultEvent(Event):
    question: str
    items: list
    filters: dict


# ---------- Workflow ----------
class RAGWorkflow(Workflow):
    def __init__(self, retriever, llm, synthesizer, **kwargs):
        super().__init__(**kwargs)
        self.retriever = retriever
        self.llm = llm
        self.synthesizer = synthesizer
        self.selector = LLMSingleSelector.from_defaults(llm=llm)
        self.query_program = LLMTextCompletionProgram.from_defaults(
            output_cls=StructuredQuery,
            llm=llm,
            prompt_template_str=(
                "Build a filter for searching a JSON database of items extracted from project documentation.\n"
                "Item types: decisions (title, summary, tags, date, status active/superseded), "
                "rules (rule, scope, notes), warnings (area, message, severity).\n"
                "Use few, short keywords. Leave keywords empty if the question asks for ALL items of a type.\n"
                "Question: {question}"
            ),
        )

    # --- shared start ---
    @step
    async def validate_query(self, ctx: Context, ev: StartEvent) -> RouteEvent | StopEvent:
        question = (ev.get("question") or "").strip()
        if len(question) < 3:
            return StopEvent(result="Please write a question (at least a few words).")
        await ctx.store.set("question", question)
        await ctx.store.set("attempts", 0)
        return RouteEvent(query=question)

    @step
    async def route(self, ctx: Context, ev: RouteEvent) -> QueryEvent | StructuredQueryEvent:
        result = await self.selector.aselect(ROUTE_CHOICES, query=ev.query)
        choice = ROUTE_CHOICES[result.selections[0].index].name
        print(f"[route] -> {choice} ({result.selections[0].reason[:100]})")
        if choice == "structured":
            return StructuredQueryEvent(question=ev.query)
        return QueryEvent(query=ev.query)

    # --- structured path ---
    @step
    async def build_and_run_query(self, ctx: Context, ev: StructuredQueryEvent) -> StructuredResultEvent | QueryEvent:
        q = await self.query_program.acall(question=ev.question)
        items = run_structured_query(q)
        print(f"[structured] filters={q.model_dump()} -> {len(items)} items")
        if not items:
            print("[structured] nothing found, falling back to semantic search")
            return QueryEvent(query=ev.question)
        return StructuredResultEvent(question=ev.question, items=items, filters=q.model_dump())

    @step
    async def structured_answer(self, ctx: Context, ev: StructuredResultEvent) -> StopEvent:
        compact = []
        for i in ev.items:
            text = i.get("title") or i.get("rule") or i.get("area")
            detail = i.get("summary") or i.get("notes") or i.get("message") or ""
            compact.append({
                "id": i["id"],
                "type": i["type"],
                "text": text,
                "detail": detail[:150],
                "status": i.get("status", ""),
                "tool": i["source"]["tool"],
                "file": i["source"]["file"],
            })
        items_text = json.dumps(compact, ensure_ascii=False)
        prompt = PromptTemplate(
            "Answer the question using ONLY these items extracted from the project documentation.\n"
            "If items conflict, prefer status 'active' over 'superseded' and mention the change.\n"
            "If several items say the same thing in different files, say it appears in several documents.\n"
            "Answer in the same language as the question - if the question is in Hebrew, answer in Hebrew.\n\n"
            "Items:\n{items}\n\nQuestion: {question}\nAnswer: "
        )
        answer = await self.llm.apredict(prompt, items=items_text, question=ev.question)
        sources = sorted({f"{i['source']['tool']} | {i['source']['file']}" for i in ev.items})
        return StopEvent(
            result=f"{answer}\n\n🗂️ Structured data ({len(ev.items)} items)\n📎 Sources:\n" + "\n".join(sources)
        )

    # --- semantic path ---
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
        return StopEvent(result=f"{response}\n\n🔎 Semantic search\n📎 Sources:\n" + "\n".join(sources))


# ---------- Components ----------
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
    timeout=120,
)


async def chat(message, history):
    return await workflow.run(question=message)


if __name__ == "__main__":
    gr.ChatInterface(fn=chat, title="Agentic Docs RAG - Router").launch()
