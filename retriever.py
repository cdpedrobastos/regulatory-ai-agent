import os
import logging
from typing import List, Dict, Any, Literal, Optional

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_ollama import OllamaEmbeddings

load_dotenv()

# Logger simples para monitoramento
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class RegulatoryRetriever:
    """Busca semântica no Qdrant usando Ollama para embeddings."""

    def __init__(self):
        self.client = QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"), port=6333)
        self.embeddings = OllamaEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
        self.colls = {
            "LGPD": os.getenv("QDRANT_COLLECTION_LGPD", "lgpd_documents"),
            "AI_ACT": os.getenv("QDRANT_COLLECTION_AI_ACT", "ai_act_documents")
        }

    def _format_result(self, hit: Any) -> Dict[str, Any]:
        """Converte o hit do Qdrant para o formato do nosso estado."""
        payload = hit.payload or {}
        return {
            "content": payload.get("page_content", ""),
            "score": hit.score,
            "metadata": payload.get("metadata", {})
        }

    def retrieve(self, query: str, law_scope: Literal["LGPD", "AI_ACT", "BOTH"], top_k: int = 5) -> List[Dict[str, Any]]:
        """Busca principal com threshold de 0.60 para filtrar ruído."""
        try:
            query_vector = self.embeddings.embed_query(query)
            target_colls = []
            threshold = 0.60 
            
            if law_scope in ("LGPD", "BOTH"): target_colls.append(self.colls["LGPD"])
            if law_scope in ("AI_ACT", "BOTH"): target_colls.append(self.colls["AI_ACT"])

            results = []
            for coll in target_colls:
                response = self.client.query_points(
                    collection_name=coll,
                    query=query_vector,
                    limit=top_k,
                    with_payload=True
                )
                
                # Filtra os documentos que atingiram o threshold mínimo
                hits = [self._format_result(hit) for hit in response.points if hit.score >= threshold]
                results.extend(hits)

            # Retorna o top_k global ordenado por score
            return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]
        except Exception as e:
            logger.error(f"Erro na recuperação: {e}")
            return []
