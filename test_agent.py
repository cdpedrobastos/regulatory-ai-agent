import os
import time
import logging
from dotenv import load_dotenv
from graph import build_graph

load_dotenv()

# Logger silencioso para o teste
logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

def run_tests():
    print("\n--- TESTES FUNCIONAIS: AGENTE REGULATÓRIO ---")
    
    try:
        workflow = build_graph()
    except Exception as e:
        print(f"❌ Falha ao compilar o grafo: {e}")
        return
    
    test_cases = [
        {"id": 1, "name": "Escopo LGPD", "query": "Quais os direitos do titular na LGPD?"},
        {"id": 2, "name": "Escopo AI Act", "query": "O que são sistemas de IA de alto risco?"},
        {"id": 3, "name": "Fallback", "query": "Como trocar o pneu de um carro?"}
    ]
    
    results = []
    
    for tc in test_cases:
        print(f"\n▶️ Teste {tc['id']}: {tc['name']}")
        print(f"   Pergunta: {tc['query']}")
        
        state = {
            "query": tc["query"], "rewritten_query": "", "law_scope": "", "documents": [],
            "analysis": "", "validation": {}, "retry_count": 0, "final_answer": "",
            "error": "", "cited_articles": []
        }
        
        try:
            res = workflow.invoke(state)
            
            # Validação simples
            docs = res.get("documents", [])
            scope = res.get("law_scope")
            passed = (len(docs) > 0 if tc["id"] < 3 else len(docs) == 0)
            
            results.append({"id": tc["id"], "name": tc["name"], "passed": passed})
            print(f"   📊 Escopo: {scope} | Docs: {len(docs)} | Resposta: {res.get('final_answer')[:50]}...")
            
        except Exception as e:
            print(f"   ❌ Erro no teste: {e}")
            results.append({"id": tc["id"], "name": tc["name"], "passed": False})

        # Evita atingir Rate Limit da Groq se rodar muitos testes
        time.sleep(5)

    print("\n--- RESUMO DOS TESTES ---")
    for r in results:
        status = "✅ OK" if r["passed"] else "❌ FALHA"
        print(f"{status} {r['name']}")
    print("-" * 30 + "\n")

if __name__ == "__main__":
    run_tests()
