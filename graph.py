import os
import logging
from typing import Literal
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

from state import AgentState
from nodes import (
    router_node,
    retriever_node,
    analyzer_node,
    validator_node,
    rewriter_node,
    fallback_node,
    uncertainty_node,
    output_node,
    MAX_RETRY_ATTEMPTS
)

load_dotenv()
# Somente erros críticos nos logs do grafo
logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

def rotear_apos_recuperacao(state: AgentState) -> Literal["fallback", "analyzer"]:
    """Decide se segue para análise ou fallback se não houver docs."""
    if state.get("error") in ["sem_documentos", "fora_de_escopo"] or not state.get("documents"):
        return "fallback"
    return "analyzer"

def rotear_apos_validacao(state: AgentState) -> Literal["output", "rewriter", "uncertainty"]:
    """Controla o loop de auto-correção."""
    val = state["validation"]
    if val.get("passed"):
        return "output"
    if state["retry_count"] >= MAX_RETRY_ATTEMPTS:
        return "uncertainty"
    return "rewriter"

def build_graph():
    """Monta o grafo do agente com LangGraph."""
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("analyzer", analyzer_node)
    graph.add_node("validator", validator_node)
    graph.add_node("rewriter", rewriter_node)
    graph.add_node("fallback", fallback_node)
    graph.add_node("uncertainty", uncertainty_node)
    graph.add_node("output", output_node)

    graph.set_entry_point("router")
    graph.add_edge("router", "retriever")
    graph.add_edge("analyzer", "validator")
    graph.add_edge("rewriter", "retriever")
    graph.add_edge("fallback", END)
    graph.add_edge("uncertainty", END)
    graph.add_edge("output", END)

    # Lógica de roteamento condicional
    graph.add_conditional_edges("retriever", rotear_apos_recuperacao)
    graph.add_conditional_edges("validator", rotear_apos_validacao)

    return graph.compile()

if __name__ == "__main__":
    workflow = build_graph()
    print("Grafo compilado com sucesso.")
