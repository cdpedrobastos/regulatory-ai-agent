from typing import List, Dict, Any, TypedDict, Literal, Optional

class AgentState(TypedDict):
    """Estado compartilhado entre os nós do grafo."""
    query: str                       # Pergunta original do usuário
    rewritten_query: str             # Consulta otimizada se a busca falhar
    law_scope: Literal["LGPD", "AI_ACT", "BOTH", "NONE", ""] # Escopo regulatório identificado
    documents: List[Dict[str, Any]]  # Chunks recuperados do Qdrant
    analysis: str                    # Análise jurídica preliminar gerada
    validation: Optional[Dict[str, Any]] # Resultado da validação (score, motivo)
    retry_count: int                 # Contador de tentativas de re-escrita
    final_answer: str                # Resposta final formatada para o usuário
    error: str                       # Erros operacionais silenciosos
    cited_articles: List[str]        # Lista de artigos citados (para o footer)
