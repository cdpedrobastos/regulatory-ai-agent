import os
import re
import logging
from typing import Dict, Any, List
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from state import AgentState
from retriever import RegulatoryRetriever

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.2-3b-preview")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
FAITHFULNESS_THRESHOLD = float(os.getenv("FAITHFULNESS_THRESHOLD", 0.7))
MAX_RETRY_ATTEMPTS = 3

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def get_llm():
    """Configura o provider do LLM (Groq por padrão, Ollama como fallback)."""
    if LLM_PROVIDER == "groq" and GROQ_API_KEY:
        return ChatGroq(model=LLM_MODEL, api_key=GROQ_API_KEY, temperature=0)
    return ChatOllama(model="llama3.2:3b", base_url=os.getenv("OLLAMA_BASE_URL"), temperature=0)

llm = get_llm()
_retriever = RegulatoryRetriever()

def router_node(state: AgentState) -> Dict[str, Any]:
    """Identifica o escopo regulatório da pergunta."""
    try:
        prompt = f"""Analise a pergunta e determine o framework regulatório envolvido.

Pergunta: {state['query']}

Responda APENAS com:
- "LGPD" para proteção de dados no Brasil.
- "AI_ACT" para regulação de IA na UE.
- "BOTH" para ambos.
- "NONE" para assuntos fora de escopo.

Resposta:"""
        response = llm.invoke([HumanMessage(content=prompt)]).content.strip().upper()
        scope = "BOTH"
        if "NONE" in response: scope = "NONE"
        elif "LGPD" in response: scope = "LGPD"
        elif "AI_ACT" in response: scope = "AI_ACT"
        return {"law_scope": scope}
    except Exception as e:
        logger.error(f"Erro no roteador: {e}")
        return {"law_scope": "BOTH"}

def retriever_node(state: AgentState) -> Dict[str, Any]:
    """Busca documentos no Qdrant com base no escopo definido."""
    try:
        if state["law_scope"] == "NONE":
            return {"documents": [], "error": "fora_de_escopo"}
            
        query = state["rewritten_query"] if state["rewritten_query"] else state["query"]
        docs = _retriever.retrieve(query, state["law_scope"])
        
        if not docs: 
            return {"documents": [], "error": "sem_documentos"}
        
        # Formata citações para o footer
        cited = []
        for d in docs:
            meta = d["metadata"]
            law = meta.get('law_id', 'N/I')
            art = meta.get('article_num')
            label = f"Art. {art}" if art else "Disposição Geral"
            cited.append(f"{law} {label}")
        
        return {"documents": docs, "cited_articles": sorted(list(set(cited)))}
    except Exception as e:
        logger.error(f"Erro no retriever: {e}")
        return {"documents": [], "error": str(e)}

def analyzer_node(state: AgentState) -> Dict[str, Any]:
    """Gera a análise jurídica baseada no contexto recuperado."""
    try:
        ctx = ""
        for i, d in enumerate(state["documents"], 1):
            ctx += f"[{i}] {d['metadata'].get('law_id')} Art.{d['metadata'].get('article_num')}: {d['content']}\n\n"
        
        prompt = f"""Como especialista jurídico, analise com objetividade:
Pergunta: {state['query']}

Contexto:
{ctx}

REGRAS:
1. Responda estritamente com base no contexto.
2. Seja direto. Máximo de 300 palavras.
3. Se o contexto for insuficiente, admita a incerteza."""
        return {"analysis": llm.invoke([HumanMessage(content=prompt)]).content.strip()}
    except Exception as e:
        logger.error(f"Erro no analisador: {e}")
        return {"analysis": "Erro na geração da análise."}

def validator_node(state: AgentState) -> Dict[str, Any]:
    """Valida se a análise é fiel ao texto original (NLI)."""
    try:
        ctx = "\n".join([f"DOC {i}: {d['content']}" for i, d in enumerate(state["documents"])])
        prompt = f"""Você é um auditor de fidelidade textual. 
Sua tarefa é verificar se as afirmações da análise são suportadas pelo contexto.

Contexto:
{ctx}

Análise:
{state['analysis']}

Responda EXATAMENTE neste formato:
Resultado: [APROVADO/REPROVADO]
Score: [0.0 a 1.0]
Motivo: [Uma frase curta]"""
        
        resp = llm.invoke([HumanMessage(content=prompt)]).content.strip()
        
        # Parsing do score e aprovação
        score_match = re.search(r"Score:\s*\[?([0-9.,]+)", resp)
        score = float(score_match.group(1).replace(",", ".")) if score_match else 0.0
        passed = score >= FAITHFULNESS_THRESHOLD
        
        reason_match = re.search(r"Motivo:\s*(.*)", resp)
        reason = reason_match.group(1) if reason_match else "Sem motivo."
        
        return {"validation": {"passed": passed, "faithfulness_score": score, "reason": reason}}
    except Exception as e:
        logger.error(f"Erro no validador: {e}")
        return {"validation": {"passed": False, "faithfulness_score": 0.0, "reason": str(e)}}

def rewriter_node(state: AgentState) -> Dict[str, Any]:
    """Otimiza a query para tentar uma nova busca após falha na validação."""
    prompt = f"Otimize esta consulta jurídica para melhor busca semântica.\nOriginal: {state['query']}\nFeedback: {state['validation']['reason']}"
    new_q = llm.invoke([HumanMessage(content=prompt)]).content.strip()
    return {"rewritten_query": new_q, "retry_count": state["retry_count"] + 1}

def fallback_node(state: AgentState) -> Dict[str, Any]:
    """Saída para perguntas fora de escopo ou sem documentos."""
    return {"final_answer": "Não encontrei base regulatória específica nos documentos para esta consulta."}

def uncertainty_node(state: AgentState) -> Dict[str, Any]:
    """Saída para quando a análise não atinge o threshold de fidelidade após tentativas."""
    return {"final_answer": "⚠️ A fidelidade textual da resposta não atingiu o nível exigido. Recomendo consulta manual."}

def output_node(state: AgentState) -> Dict[str, Any]:
    """Formata a resposta final com as referências."""
    ref = ", ".join(state['cited_articles'])
    footer = f"\n\n---\n📖 Referências: {ref}\n✅ Fidelidade: {state['validation'].get('faithfulness_score', 0.0):.2f}"
    return {"final_answer": state["analysis"] + footer}
