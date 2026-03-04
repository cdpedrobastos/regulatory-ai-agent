## Documentos Necessários

Este repositório não inclui os documentos brutos por questões de tamanho e licenciamento.

### LGPD (Brasil)
- Arquivo esperado: `data/raw/lgpd/lgpd-13709_2018.txt`
- Fonte Oficial: [Planalto.gov.br](https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm)
- Instrução: Salve o conteúdo em um arquivo `.txt` com encoding `latin-1`.

### EU AI Act (União Europeia)
- Arquivo esperado: `data/raw/ai_act/eu_ai_act_2024.html`
- Fonte Oficial: [EUR-Lex](https://eur-lex.europa.eu/legal-content/PT/TXT/HTML/?uri=OJ:L_202401689)
- Instrução: Baixe a versão em Português (PT) no formato HTML.

---

Após colocar os arquivos nos diretórios corretos, execute:
```bash
python ingest.py
```
Isso irá processar, fragmentar e vetorizar os documentos no Qdrant.
