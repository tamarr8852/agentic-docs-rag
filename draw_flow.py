"""Generates an interactive HTML flow diagram of the RAG workflow."""
from llama_index.utils.workflow import draw_all_possible_flows
from workflow_agent import RAGWorkflow

draw_all_possible_flows(RAGWorkflow, filename="workflow_flow.html")
print("Saved workflow_flow.html")
