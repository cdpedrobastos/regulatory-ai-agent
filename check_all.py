import os
import sys
import httpx
from qdrant_client import QdrantClient
from dotenv import load_dotenv

load_dotenv()

# Configurações carregadas do .env
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.2-3b-preview")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

def log_status(servico: str, status: bool, info: str = ""):
    print(f"{'✅' if status else '❌'} {servico.ljust(25)}: {info}")

def check_qdrant():
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        colls = [c.name for c in client.get_collections().collections]
        log_status("Qdrant (Banco)", True, f"Online. Coleções: {colls}")
        
        for coll in colls:
            res, _ = client.scroll(collection_name=coll, limit=1)
            if not res:
                print(f"   ⚠️  Aviso: Coleção '{coll}' parece estar vazia.")
        return True
    except Exception as e:
        log_status("Qdrant (Banco)", False, str(e))
        return False

def check_groq():
    if LLM_PROVIDER != "groq": return True
    if not GROQ_API_KEY:
        log_status("Groq (API Key)", False, "Chave ausente no .env")
        return False
    
    try:
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
        resp = httpx.get("https://api.groq.com/openai/v1/models", headers=headers, timeout=5)
        if resp.status_code == 200:
            log_status("Groq (Serviço)", True, f"Autorizado. Modelo: {LLM_MODEL}")
            return True
        log_status("Groq (Serviço)", False, f"Erro HTTP {resp.status_code}")
        return False
    except Exception as e:
        log_status("Groq (Serviço)", False, "Erro de conexão.")
        return False

def check_ollama():
    try:
        resp = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m['name'] for m in resp.json().get('models', [])]
        
        emb_ok = any(EMBEDDING_MODEL in m for m in models)
        log_status("Ollama (Embeddings)", emb_ok, f"Modelo {EMBEDDING_MODEL} {'OK' if emb_ok else 'Ausente'}")
        return emb_ok
    except Exception:
        log_status("Ollama (Serviço)", False, f"Inacessível em {OLLAMA_URL}")
        return False

if __name__ == "__main__":
    print("\n--- VALIDANDO INFRAESTRUTURA ---")
    
    ok = all([check_qdrant(), check_groq(), check_ollama()])
    
    print("-" * 30)
    if ok:
        print("🚀 Tudo pronto para rodar o agente.\n")
        sys.exit(0)
    else:
        print("❌ Existem pendências na infraestrutura.\n")
        sys.exit(1)
