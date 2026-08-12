# TriaSaúde — Triagem de Saúde com IA

Esta é a **nova interface em Streamlit** do TriaSaúde, conectada diretamente à infraestrutura real de dados e IA.

O projeto utiliza **RAG (Retrieval-Augmented Generation)** cruzando os sintomas relatados pelo paciente com uma **base de dados oficial do governo (Protocolos do Ministério da Saúde)**. O sistema busca por similaridade semântica na tabela `protocolos_saude` via pgvector no Supabase, classifica o risco clínico de forma segura usando a API do Google Gemini, e em seguida cruza a gravidade com a tabela `unidades_saude` para indicar a unidade de atendimento mais próxima e apropriada (UBS, UPA ou SAMU).

Pré-requisitos (precisam já estar prontos no Supabase antes de usar este app):
- Tabela `protocolos_saude` populada (rodando `ingest_protocolos.py` ou o workflow
  `ingestao_protocolos_n8n.json`)
- Tabela `unidades_saude` populada (rodando `insert_unidades_saude.sql`)
- Função `match_protocolos_saude` criada (vem no `supabase_protocolos_gemini.sql`)

## Rodar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

Abre em `http://localhost:8501`. Preenche na barra lateral: chave da API Gemini e os
dados de conexão do Supabase (host, porta, usuário, senha, database) — os mesmos valores
que você já usa no `.env` do script de ingestão.

## Deploy gratuito (Streamlit Community Cloud)

1. Cria um repositório no GitHub e sobe esta pasta (`app.py`, `requirements.txt`, este
   `README.md`). **Não sobe nenhum arquivo com suas chaves/senha reais.**
2. Acessa https://share.streamlit.io, faz login com GitHub, clica **"New app"**, escolhe
   o repositório e o arquivo `app.py`.
3. Em **Advanced settings → Secrets**, adiciona:
   ```toml
   GEMINI_API_KEY = "AIza..."

   [supabase]
   host = "aws-0-us-west-2.pooler.supabase.com"
   port = "5432"
   user = "postgres.uvgcjkpyklxqtqnnunix"
   password = "suaSenhaAquiLiteral#comCaracteresEspeciais"
   dbname = "postgres"
   ```
   O app lê esses valores automaticamente e pré-preenche os campos da sidebar — assim
   quem for testar não precisa saber suas credenciais, só abrir a URL pública.
4. Clica em **Deploy**.

## Diferenças em relação ao workflow n8n de produção

- A busca de unidade mais próxima usa distância geográfica real (`earthdistance`)
  **somente** se latitude/longitude forem informadas programaticamente; esta interface
  web não tem como pedir a localização do navegador do jeito que o WhatsApp pede, então
  o campo "bairro" na sidebar é o critério disponível aqui.
- O modelo de chat usado é `gemini-flash-latest` (mesma família usada no node Gemini Chat
  Model do n8n).
- Um expander "Ver trechos de protocolo usados (RAG)" mostra, para fins de avaliação
  acadêmica, exatamente quais trechos foram recuperados do banco vetorial e o score de
  similaridade de cada um — útil para demonstrar que o RAG está de fato acontecendo,
  não é só o LLM respondendo do conhecimento geral dele.

