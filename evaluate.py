import os
import json
import time
import re
import logging
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any
from dotenv import load_dotenv

# LangChain Groq (Native 0.3.x)
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

# Agent Graph
from graph import build_graph

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

# --- EVALUATION DATASET ---
EVAL_DATASET = [
    # LGPD — 4 perguntas
    {
        "question": "Quais são os direitos do titular de dados pessoais previstos na LGPD?",
        "ground_truth": "A LGPD prevê os seguintes direitos ao titular: confirmação da existência de tratamento, acesso aos dados, correção de dados incompletos ou inexatos, anonimização ou eliminação de dados desnecessários, portabilidade, eliminação dos dados tratados com consentimento, informação sobre compartilhamento, possibilidade de não fornecer consentimento e revogação do consentimento.",
        "category": "LGPD"
    },
    {
        "question": "Uma empresa pode tratar dados pessoais sensíveis sem consentimento do titular?",
        "ground_truth": "Sim, em hipóteses específicas previstas no Art. 11 da LGPD, como cumprimento de obrigação legal, execução de políticas públicas, estudos por órgão de pesquisa, exercício regular de direitos e proteção da vida.",
        "category": "LGPD"
    },
    {
        "question": "Quais são as bases legais para o tratamento de dados pessoais na LGPD?",
        "ground_truth": "O Art. 7 da LGPD prevê 10 bases legais: consentimento, obrigação legal, execução de políticas públicas, estudos de pesquisa, execução de contrato, exercício regular de direitos, proteção da vida, tutela da saúde, interesse legítimo e proteção do crédito.",
        "category": "LGPD"
    },
    {
        "question": "O que é a ANPD e quais são suas competências?",
        "ground_truth": "A ANPD é a Autoridade Nacional de Proteção de Dados, órgão responsável por zelar pela proteção de dados pessoais, elaborar diretrizes para a Política Nacional de Proteção de Dados, fiscalizar e aplicar sanções em caso de descumprimento da LGPD.",
        "category": "LGPD"
    },
    # AI Act — 4 perguntas
    {
        "question": "Quais práticas de IA são proibidas pelo AI Act?",
        "ground_truth": "O AI Act proíbe sistemas que usem técnicas subliminares, que explorem vulnerabilidades de grupos específicos, sistemas de crédito social por autoridades públicas e identificação biométrica remota em tempo real em espaços públicos para fins de aplicação da lei, com exceções.",
        "category": "AI_ACT"
    },
    {
        "question": "Quais são as obrigações dos fornecedores de sistemas de IA de alto risco?",
        "ground_truth": "Fornecedores de sistemas de IA de alto risco devem implementar sistema de gestão de qualidade, manter documentação técnica, garantir supervisão humana, realizar avaliação de conformidade, registrar o sistema na base de dados da UE e elaborar declaração de conformidade.",
        "category": "AI_ACT"
    },
    {
        "question": "O que são modelos de IA de uso geral e como são regulados pelo AI Act?",
        "ground_truth": "Modelos de IA de uso geral são modelos treinados com grande quantidade de dados para múltiplas tarefas. O AI Act exige documentação técnica, cumprimento de direitos autorais e publicação de resumos dos dados de treino. Modelos com risco sistêmico têm obrigações adicionais.",
        "category": "AI_ACT"
    },
    {
        "question": "Como o AI Act classifica os sistemas de IA por nível de risco?",
        "ground_truth": "O AI Act classifica sistemas de IA em quatro níveis: risco inaceitável (proibidos), alto risco (sujeitos a requisitos rigorosos), risco limitado (obrigações de transparência) e risco mínimo (sem obrigações específicas).",
        "category": "AI_ACT"
    },
    # BOTH — 2 perguntas
    {
        "question": "Quais são as obrigações de transparência para sistemas de IA que processam dados pessoais?",
        "ground_truth": "Pela LGPD, o controlador deve informar o titular sobre o tratamento automatizado de dados. Pelo AI Act, sistemas de IA que interagem com humanos devem informar que se trata de um sistema de IA. Combinados, exigem transparência sobre a lógica do processamento e os direitos do titular.",
        "category": "BOTH"
    },
    {
        "question": "Uma empresa brasileira que usa IA para análise de crédito tem obrigações tanto pela LGPD quanto pelo AI Act?",
        "ground_truth": "Pela LGPD, o titular tem direito à revisão de decisões automatizadas (Art. 20) e o controlador deve informar os critérios utilizados. O AI Act pode se aplicar se a empresa operar no mercado europeu, classificando sistemas de scoring de crédito como alto risco conforme Anexo III.",
        "category": "BOTH"
    }
]

# --- MANUAL JUDGE IMPLEMENTATION ---
class ManualJudge:
    def __init__(self):
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0
        )

    def _get_response(self, prompt: str) -> str:
        time.sleep(3) # Respect rate limits
        return self.llm.invoke([HumanMessage(content=prompt)]).content.strip()

    def evaluate_faithfulness(self, context: str, answer: str) -> float:
        prompt = f"""Você é um auditor de fidelidade factual (NLI).
Dado o CONTEXTO e a RESPOSTA abaixo, liste cada afirmação factual da resposta e indique se ela está suportada pelo contexto (SIM/NÃO).

CONTEXTO:
{context}

RESPOSTA:
{answer}

Formato de saída:
Afirmação 1: [SIM/NÃO]
...
Score: [SIM/TOTAL]"""
        resp = self._get_response(prompt)
        
        sim_count = len(re.findall(r"SIM", resp, re.IGNORECASE))
        nao_count = len(re.findall(r"NÃO", resp, re.IGNORECASE))
        total = sim_count + nao_count
        
        return sim_count / total if total > 0 else 0.0

    def evaluate_relevancy(self, question: str, answer: str) -> float:
        prompt = f"""Você é um avaliador de relevância.
A resposta abaixo endereça diretamente a pergunta? 
Responda com um score de 0.0 a 1.0 e uma justificativa de uma linha.

PERGUNTA: {question}
RESPOSTA: {answer}

Formato de saída:
Score: [X.X]
Justificativa: [Texto]"""
        resp = self._get_response(prompt)
        
        score_match = re.search(r"Score:\s*\[?([0-9.,]+)", resp)
        if score_match:
            return float(score_match.group(1).replace(",", "."))
        return 0.0

    def evaluate_precision(self, question: str, contexts: List[str]) -> float:
        context_text = "\n".join([f"DOC {i+1}: {c}" for i, c in enumerate(contexts)])
        prompt = f"""Você é um avaliador de precisão de contexto.
Dos seguintes trechos recuperados, quantos são genuinamente relevantes para responder a pergunta?
Responda APENAS com o formato solicitado.

PERGUNTA: {question}

CONTEXTO:
{context_text}

Formato de saída:
relevantes=[N]
total=[M]
Score: [N/M]"""
        resp = self._get_response(prompt)
        
        rel_match = re.search(r"relevantes=\[?(\d+)", resp)
        total_match = re.search(r"total=\[?(\d+)", resp)
        
        if rel_match and total_match:
            n = int(rel_match.group(1))
            m = int(total_match.group(1))
            return n / m if m > 0 else 0.0
        return 0.0

# --- DATA COLLECTION ---
def collect_agent_responses(eval_dataset: List[Dict]):
    workflow = build_graph()
    collected = []
    
    logger.info(f"Starting data collection for {len(eval_dataset)} questions...")
    
    for i, item in enumerate(eval_dataset):
        logger.info(f"Processing ({i+1}/{len(eval_dataset)}): {item['question']}")
        
        try:
            initial_state = {
                "query": item["question"],
                "rewritten_query": "",
                "law_scope": "", 
                "documents": [],
                "analysis": "",
                "validation": {}, 
                "retry_count": 0,
                "final_answer": "",
                "error": "",
                "cited_articles": []
            }
            
            result = workflow.invoke(initial_state)
            answer = result.get("final_answer", "")
            contexts = [doc["content"] for doc in result.get("documents", [])]
            
            if not contexts:
                logger.warning(f"Skipping question '{item['question']}': No context retrieved.")
                continue
                
            collected.append({
                "question": item["question"],
                "answer": answer,
                "contexts": contexts,
                "ground_truth": item["ground_truth"],
                "category": item["category"]
            })
            
            # Increased sleep to 15s to avoid 503 (Over capacity) and 429 (Rate Limit)
            logger.info("Sleeping 15s between questions to stabilize Groq quota...")
            time.sleep(15)
            
        except Exception as e:
            logger.error(f"Error collecting response for '{item['question']}': {e}")
            continue
            
    return collected

# --- EXECUTION ---
def run_evaluation():
    cache_path = "collected_responses.json"
    
    if os.path.exists(cache_path):
        logger.info(f"Cache found at {cache_path}. Skipping agent collection.")
        with open(cache_path, "r", encoding="utf-8") as f:
            collected = json.load(f)
    else:
        collected = collect_agent_responses(EVAL_DATASET)
        if collected:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(collected, f, ensure_ascii=False, indent=2)
            logger.info(f"Responses saved to {cache_path}")

    if not collected:
        logger.error("No valid responses collected.")
        return

    logger.info(f"Starting Manual Evaluation with Llama-3.3-70B on {len(collected)} samples...")
    judge = ManualJudge()
    results = []

    for item in collected:
        logger.info(f"Judging: {item['question'][:50]}...")
        
        context_full = "\n".join(item["contexts"])
        
        f_score = judge.evaluate_faithfulness(context_full, item["answer"])
        r_score = judge.evaluate_relevancy(item["question"], item["answer"])
        p_score = judge.evaluate_precision(item["question"], item["contexts"])
        
        results.append({
            "question": item["question"],
            "category": item["category"],
            "faithfulness": f_score,
            "answer_relevancy": r_score,
            "context_precision": p_score
        })

    # Analysis and Reporting
    df = pd.DataFrame(results)
    cat_summary = df.groupby("category")[["faithfulness", "answer_relevancy", "context_precision"]].mean()
    cat_summary["N"] = df.groupby("category")["question"].count()
    
    overall = df[["faithfulness", "answer_relevancy", "context_precision"]].mean()
    
    print("\n" + "="*60)
    print("        REGULATORY AI AGENT - MANUAL EVALUATION REPORT")
    print("="*60)
    print("\nRESULTS BY CATEGORY:")
    print(cat_summary.to_string())
    print("\nOVERALL PERFORMANCE:")
    print(f"Faithfulness      : {overall['faithfulness']:.4f}")
    print(f"Answer Relevancy  : {overall['answer_relevancy']:.4f}")
    print(f"Context Precision : {overall['context_precision']:.4f}")
    print("-" * 60)

    # Save outputs
    output_path = "evaluation_results.json"
    report_data = {
        "timestamp": datetime.now().isoformat(),
        "model_judge": "llama-3.3-70b-versatile",
        "results_by_category": cat_summary.to_dict(orient="index"),
        "results_overall": overall.to_dict(),
        "raw_scores": df.to_dict(orient="records")
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)
        
    df.to_csv("ragas_report.csv", index=False)
    logger.info("Evaluation complete. Results saved.")

if __name__ == "__main__":
    run_evaluation()
