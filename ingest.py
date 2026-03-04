import os
import re
import logging
import unicodedata
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from tqdm import tqdm

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.http import models

load_dotenv()

# Log básico
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def classificar_tipo_clausula(texto: str) -> str:
    """Classifica o chunk com base em palavras-chave jurídicas."""
    t = texto.lower()
    if any(w in t for w in ['define-se', 'considera-se', 'significa', 'entende-se']):
        return 'Definicao'
    if any(w in t for w in ['multa', 'penalidade', 'infração', 'sanção', 'coima']):
        return 'Sancao'
    if any(w in t for w in ['deve ', 'deverá', 'deverão', 'é obrigatório']):
        return 'Obrigacao'
    if any(w in t for w in ['aplica-se', 'âmbito', 'não se aplica']):
        return 'Escopo'
    return 'Geral'

def extrair_num_artigo(texto: str) -> int | None:
    """Regex para capturar o número do artigo em PT-BR e formatos da UE."""
    normalized = texto.replace('\xa0', ' ').replace('\u00a0', ' ')
    match = re.search(r'(?:Artigo|Art\.?)\s*(\d+)', normalized, re.IGNORECASE)
    return int(match.group(1)) if match else None

class IngestionLayer:
    """Camada para processar documentos e popular o Qdrant."""
    
    def __init__(self):
        self.qdrant_host = os.getenv("QDRANT_HOST", "localhost")
        self.client = QdrantClient(host=self.qdrant_host, port=6333)
        self.embeddings = OllamaEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
        # Splitter focado em manter a integridade dos artigos
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            separators=["\n\nArt.", "\n\nArtigo", "\n\n§", "\n\nParágrafo", "\n\n", "\n", ". ", " "]
        )

    def _ler_conteudo(self, file_path: Path) -> str:
        """Lê HTML ou TXT e normaliza o texto."""
        if file_path.suffix.lower() == '.html':
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                soup = BeautifulSoup(f, "html.parser")
            # Remove lixo de tags HTML
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            return unicodedata.normalize('NFKC', soup.get_text(separator="\n", strip=True))
        
        raw = file_path.read_bytes()
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            text = raw.decode('latin-1')
        
        text = unicodedata.normalize('NFKC', text)
        # Padroniza menções a Artigos
        text = re.sub(r'(?i)Art(?:igo|\.)?\s*(\d+)', r'Art. \1', text)
        return re.sub(r'\n{3,}', '\n\n', text).strip()

    def processar_arquivo(self, file_path: Path) -> List[Dict[str, Any]]:
        """Processa um arquivo individual e gera chunks com metadados."""
        parent = file_path.parent.name.lower()
        law_id = "LGPD" if "lgpd" in parent else "AI_ACT"
        jurisdiction = "BR" if "lgpd" in parent else "EU"

        content = self._ler_conteudo(file_path)
        raw_chunks = self.splitter.split_text(content)
        
        valid_chunks = []
        for text in raw_chunks:
            if len(text) < 100: continue
            
            valid_chunks.append({
                "page_content": text,
                "metadata": {
                    "law_id": law_id,
                    "jurisdiction": jurisdiction,
                    "article_num": extrair_num_artigo(text),
                    "clause_type": classificar_tipo_clausula(text),
                    "source_file": file_path.name
                }
            })
        return valid_chunks

    def _preparar_colecao(self, collection_name: str):
        """Recria a coleção no Qdrant para garantir novos dados."""
        existing = [c.name for c in self.client.get_collections().collections]
        if collection_name in existing:
            self.client.delete_collection(collection_name)
        
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE)
        )

    def run(self):
        """Execução principal da ingestão."""
        raw_dir = Path("data/raw")
        files = list(raw_dir.glob("**/*.txt")) + list(raw_dir.glob("**/*.html"))
        
        if not files:
            logger.error("Nenhum arquivo encontrado para ingestão.")
            return

        all_chunks = []
        for f in files:
            try:
                all_chunks.extend(self.processar_arquivo(f))
            except Exception as e:
                logger.error(f"Erro ao processar {f.name}: {e}")

        # Ingestão por coleção
        for law_id, env_key in [("LGPD", "QDRANT_COLLECTION_LGPD"), ("AI_ACT", "QDRANT_COLLECTION_AI_ACT")]:
            coll_name = os.getenv(env_key)
            data = [c for c in all_chunks if c['metadata']['law_id'] == law_id]
            
            if not data: continue
            
            self._preparar_colecao(coll_name)
            vector_store = Qdrant(client=self.client, collection_name=coll_name, embeddings=self.embeddings)
            
            batch_size = 50
            for i in tqdm(range(0, len(data), batch_size), desc=f"Ingerindo {law_id}"):
                batch = data[i:i + batch_size]
                vector_store.add_texts(
                    texts=[b['page_content'] for b in batch],
                    metadatas=[b['metadata'] for b in batch]
                )

if __name__ == "__main__":
    IngestionLayer().run()
