import os
import sys
import logging
from typing import Dict, Any
from dotenv import load_dotenv
from graph import build_graph

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.2-3b-preview")
VERSION = "1.1.2"

# Silencia logs desnecessários
logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

def exibir_cabecalho():
    print(f"\n--- REGULATORY AI AGENT v{VERSION} ---")
    print(f"Modelo: {LLM_MODEL} | Status: Online")
    print("-" * 40)

def main():
    exibir_cabecalho()
    print("Iniciando sistema...")
    try:
        workflow = build_graph()
        print("Pronto! (Comandos: limpar, ajuda, sair)\n")
    except Exception as e:
        print(f"Erro na inicialização: {e}")
        sys.exit(1)

    while True:
        try:
            u_input = input("\n👤 Você: ").strip()
            if not u_input: continue
            
            cmd = u_input.lower()
            if cmd in ["sair", "exit", "quit"]: break
            if cmd == "limpar":
                os.system("cls" if os.name == "nt" else "clear")
                exibir_cabecalho()
                continue
            if cmd in ["ajuda", "help"]:
                print("\n💡 Exemplo: 'Quais os direitos do titular na LGPD?'")
                continue

            print("🤖 Analisando...")
            state = {
                "query": u_input, "rewritten_query": "", "law_scope": "", "documents": [],
                "analysis": "", "validation": {}, "retry_count": 0, "final_answer": "",
                "error": "", "cited_articles": []
            }
            
            res = workflow.invoke(state)
            
            print("\n--- RESPOSTA DO AGENTE ---")
            print(res.get("final_answer", "Nenhuma resposta gerada."))
            print("-" * 30)

            # Footer com métricas simplificadas
            val = res.get("validation", {})
            f_score = val.get("faithfulness_score", 0.0)
            print(f"📊 Escopo: {res.get('law_scope')} | Fidelidade: {f_score:.2f} | Docs: {len(res.get('documents', []))}")

        except KeyboardInterrupt:
            print("\nEncerrando...")
            break
        except Exception as e:
            print(f"\nErro operacional: {e}")

if __name__ == "__main__":
    main()
