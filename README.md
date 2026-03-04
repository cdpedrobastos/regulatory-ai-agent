# Agente IA Regulatório
**Versão:** 1.1.2  
**Foco:** Conformidade LGPD (Brasil) & EU AI Act (União Europeia)  
**Arquitetura:** Agentic Self-Correction RAG (Loop de Auto-Correção)

Este projeto é um agente inteligente especializado em normas regulatórias, desenvolvido para navegar com precisão entre a LGPD brasileira e o AI Act da União Europeia. Diferente de um RAG tradicional que apenas "cola" contextos, este sistema utiliza uma arquitetura de auto-correção para validar a fidelidade factual de cada resposta.

---

## 1. Arquitetura do Sistema

Utilizei a arquitetura **Self-RAG** orquestrada via **LangGraph**. O diferencial aqui é que o agente avalia criticamente os documentos recuperados e sua própria análise antes de entregar o resultado final, permitindo ciclos de re-escrita automáticos em caso de baixa confiança.

### 1.1 Camada de Ingestão e Vetorização
*   **Fontes:** Documentos brutos (LGPD em .txt e AI Act em .html).
*   **Granularidade:** Chunks de ~1000 tokens com foco em manter a integridade dos Artigos. Utilizei separadores customizados para a estrutura legal: `\n\nArt.`, `\n\nArtigo`, `\n\n§`.
*   **Metadados:** Cada chunk carrega informações contextuais críticas: `article_num`, `clause_type`, `jurisdiction` e `law_id`.
*   **Embeddings:** `nomic-embed-text` rodando localmente via **Ollama**.
*   **Banco de Vetores:** **Qdrant** em Docker, utilizando a API de `query_points` para alta performance.

### 1.2 Camada de Recuperação (Retriever)
Implementei uma lógica de **Threshold Uniforme** para ambas as coleções:
*   **Threshold:** Fixado em **0.60** para LGPD e AI Act. Embora tenha testado thresholds diferenciados, reverti para a uniformidade para manter a consistência dos resultados apresentados na Seção 4.1.

---

## 2. Stack Tecnológica

| Componente | Tecnologia | Justificativa |
| :--- | :--- | :--- |
| **Orquestração** | **LangGraph** | Gerenciamento de ciclos e persistência de estado. |
| **LLM (Agente)** | **Llama 3.1 8B (Groq)** | Resposta rápida (<1s) e custo zero no Tier Free. |
| **LLM (Auditor)** | **Llama 3.3 70B (Groq)** | Modelo superior como "Juiz" para validar o agente menor. |
| **Vetorização** | **Ollama** | Embeddings locais para privacidade e economia de tokens. |
| **Banco Vetorial** | **Qdrant** | Filtragem avançada e busca vetorial densa. |

---

## 3. Fluxo de Decisão (Self-RAG)

```mermaid
graph TD
    Start((Início)) --> Router{Roteador}
    Router -- LGPD/AI Act --> Retriever[Recuperador]
    Router -- NONE --> Fallback[Fallback]
    Retriever -- Docs Encontrados --> Analyzer[Analisador]
    Retriever -- Sem Docs --> Fallback
    Analyzer --> Validator{Validador 8B}
    Validator -- Score < 0.7 --> Rewriter[Re-escritor]
    Rewriter --> Retriever
    Validator -- Score >= 0.7 --> Output[Saída]
    Validator -- 3 Tentativas --> Uncertainty[Incerteza]
    Output --> End((Fim))
    Uncertainty --> End
    Fallback --> End
```

---

## 4. Auditoria e Métricas (LLM-as-a-Judge)

Decidi abandonar frameworks externos de avaliação que se mostraram instáveis e implementei um sistema de auditoria proprietário no script `evaluate.py`. Utilizo o **Llama 3.3 70B** como um juiz externo e independente para evitar o **Internal Drift** (quando o modelo menor valida as próprias alucinações).

### 4.1 Resultados Oficiais da Avaliação Externa

| Categoria | Faithfulness | Answer Relevancy | Context Precision | N |
| :--- | :--- | :--- | :--- | :--- |
| **LGPD** | 0.63 | 0.95 | 0.35 | 4 |
| **AI Act** | 0.84 | 0.93 | 0.75 | 4 |
| **BOTH** | 0.93 | 0.95 | 0.50 | 2 |
| **Overall** | **0.78** | **0.94** | **0.54** | **10** |

---

## 5. Limitações Conhecidas

*   **LGPD Context Precision Baixo (0.35):** Notei que o vocabulário da LGPD é muito homogêneo, o que causa ruído no retriever. Planejo mitigar isso com thresholds adaptativos por coleção em versões futuras.
*   **Internal Drift Confirmado:** Identifiquei que o validador interno (8B) é ligeiramente mais otimista (0.80) que o juiz externo (0.78). A diferença de 0.02 indica um drift controlado, mas real.
*   **Inferência via Groq API:** Como meu hardware local possui apenas 8GB de RAM, optei pela Groq para a inferência dos modelos Llama. No entanto, os embeddings permanecem locais para garantir a privacidade dos dados.

---

## 6. Principais Decisões Técnicas

*   **Migração para Groq:** Realizada para rodar o Llama 3.1 8B com latência inferior a 1s.
*   **Uncertainty Node:** Criei este nó como uma rota de segurança. Se o ciclo de correção falhar 3 vezes, o agente admite incerteza em vez de inventar uma resposta.
*   **Score NONE no Router:** Proteção contra perguntas fora de escopo, evitando o gasto desnecessário de tokens.

---

## 7. Estrutura do Projeto

*   `ingest.py`: Script para processamento e vetorização dos documentos brutos.
*   `check_all.py`: Validador de sanidade para garantir que o ambiente e coleções estão prontos.
*   `retriever.py`: Lógica de busca semântica e filtragem no Qdrant.
*   `state.py`: Definição do estado compartilhado do agente (TypedDict).
*   `nodes.py`: Implementação dos nós de decisão e processamento do LangGraph.
*   `graph.py`: Orquestração do fluxo de trabalho e definição das arestas do grafo.
*   `main.py`: Ponto de entrada para interação via CLI com o agente.
*   `test_agent.py`: Testes unitários para validar a lógica de roteamento e resposta.
*   `evaluate.py`: Framework de avaliação proprietário (Manual Judge).
*   `docker-compose.yml`: Orquestração dos containers Qdrant e Ollama.
*   `.env.example`: Exemplo das variáveis de ambiente necessárias.

### 7.1 Requisitos de Sistema
*   Python 3.11+
*   Docker Desktop (para Qdrant e Ollama)
*   Mínimo 8GB de RAM
*   API Key da Groq (Tier gratuito atende ao Agente)

---

## 8. Inicialização do Agente

Para rodar o projeto localmente, siga estes passos em ordem:

1. **Ambiente:** Crie e ative um ambiente Conda (ou venv):
   ```bash
   conda create -n regulatory-agent python=3.11
   conda activate regulatory-agent
   ```
2. **Dependências:** Instale as bibliotecas necessárias:
   ```bash
   pip install -r requirements.txt
   ```
3. **Infraestrutura:** Suba os containers do Qdrant e Ollama:
   ```bash
   docker-compose up -d
   ```
4. **Embeddings:** Baixe o modelo de embeddings no Ollama:
   ```bash
   ollama pull nomic-embed-text
   ```
5. **Ingestão:** Processe os documentos para o banco vetorial:
   ```bash
   python ingest.py
   ```
6. **Sanidade:** Verifique se a infraestrutura está respondendo:
   ```bash
   python check_all.py
   ```
7. **Teste Funcional:** Valide se o grafo e as buscas estão funcionando:
   ```bash
   python test_agent.py
   ```
8. **Execução:** Inicie o agente para interação:
   ```bash
   python main.py
   ```

---

## 9. Guia de Configuração (.env)

```env
# Configurações do Agente
LLM_MODEL=llama-3.1-8b-instant
GROQ_API_KEY=your_key_here
OLLAMA_BASE_URL=http://localhost:11434

# Thresholds de Qualidade
SIMILARITY_THRESHOLD=0.6
FAITHFULNESS_THRESHOLD=0.7

# Configurações do Auditor (Judge)
EVALUATOR_LLM_MODEL=llama-3.3-70b-versatile
```

---
**Aviso:** Este projeto é um protótipo para fins de conformidade técnica e não substitui o parecer de um advogado especializado.
