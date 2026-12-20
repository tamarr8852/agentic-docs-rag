import os
import json
import time
from datetime import datetime
from typing import Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.program import LLMTextCompletionProgram
from llama_index.llms.cohere import Cohere
from loader import load_documents

load_dotenv()


# ---------- Schema ----------
class Decision(BaseModel):
    title: str = Field(description="Short title of the decision")
    summary: str = Field(description="One sentence describing what was decided")
    tags: list[str] = Field(default_factory=list, description="Topics, e.g. db, ui, design, architecture")
    date: Optional[str] = Field(None, description="Date of the decision if written in the text (YYYY-MM-DD)")
    status: Literal["active", "superseded"] = Field(
        "active", description="'superseded' if the text says this decision was replaced or changed later"
    )

class Rule(BaseModel):
    rule: str = Field(description="The rule or guideline")
    scope: str = Field(description="Area it applies to, e.g. ui, db, code")
    notes: Optional[str] = Field(None, description="Exceptions or extra notes")

class Warning(BaseModel):
    area: str = Field(description="Component or area, e.g. fines, auth")
    message: str = Field(description="What to be careful about")
    severity: Literal["low", "medium", "high"] = "medium"

class ExtractedItems(BaseModel):
    decisions: list[Decision] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list)
    warnings: list[Warning] = Field(default_factory=list)


# ---------- Extraction ----------
llm = Cohere(api_key=os.environ["COHERE_API_KEY"], model="command-a-03-2025")

program = LLMTextCompletionProgram.from_defaults(
    output_cls=ExtractedItems,
    llm=llm,
    prompt_template_str=(
        "Extract structured items from this section of documentation written by an AI coding tool.\n"
        "- decisions: technical or design decisions that were made (including colors, DB fields, languages)\n"
        "- rules: guidelines or rules that must be followed\n"
        "- warnings: sensitive components or things not to touch\n"
        "If the text says a decision was replaced or changed, extract BOTH the old one "
        "(status='superseded') and the new one (status='active').\n"
        "Each item must be an object with the fields defined in the schema, not a plain string.\n"
        "Inside JSON string values, do not use unescaped double quotes.\n"
        "Keep the original language of the text. Extract only what is explicitly written. "
        "If there is nothing to extract, return empty lists.\n\n"
        "Section: {section}\n"
        "Content:\n{text}"
    ),
)


def extract_with_retry(text, section, max_tries=3):
    for attempt in range(1, max_tries + 1):
        try:
            return program(text=text, section=section)
        except Exception as e:
            print(f"  !! attempt {attempt} failed: {str(e)[:120]}")
            if attempt < max_tries:
                time.sleep(10 * attempt)   # wait longer after each failure
    return None


documents = load_documents()
sections = MarkdownNodeParser().get_nodes_from_documents(documents)
print(f"{len(documents)} files -> {len(sections)} sections")

output = {
    "schema_version": "1.1",
    "generated_at": datetime.now().isoformat(),
    "sources": [
        {"tool": d.metadata["tool"], "file": d.metadata["file_path"], "last_modified": d.metadata["last_modified"]}
        for d in documents
    ],
    "items": {"decisions": [], "rules": [], "warnings": []},
}
counters = {"decisions": 0, "rules": 0, "warnings": 0}
prefix = {"decisions": "dec", "rules": "rule", "warnings": "warn"}
failed_sections = []

for i, node in enumerate(sections, start=1):
    meta = node.metadata
    section = meta.get("header_path", "/")
    if len(node.text.strip()) < 40:
        continue
    print(f"[{i}/{len(sections)}] {meta['tool']} | {meta['file_name']} | {section}")

    extracted = extract_with_retry(node.text, section)
    if extracted is None:
        failed_sections.append(f"{meta['file_name']} | {section}")
        continue

    for kind in ["decisions", "rules", "warnings"]:
        for item in getattr(extracted, kind):
            counters[kind] += 1
            record = item.model_dump()
            record["id"] = f"{prefix[kind]}-{counters[kind]:03d}"
            record["source"] = {"tool": meta["tool"], "file": meta["file_name"], "anchor": section}
            record["observed_at"] = meta["last_modified"]
            output["items"][kind].append(record)

    time.sleep(3.5)

os.makedirs("data", exist_ok=True)
with open("data/extracted.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("Done!", counters)
if failed_sections:
    print("Sections that failed after all retries:", failed_sections)