"""
Ingestão de protocolos de saúde para o Supabase (RAG do TriaSaúde) - versão Gemini.

Pré-requisitos:
    pip install google-genai psycopg2-binary python-dotenv

Variáveis de ambiente necessárias, lidas automaticamente de um arquivo .env
na mesma pasta deste script:
    GEMINI_API_KEY    -> sua chave da API do Gemini (https://aistudio.google.com/apikey)
    SUPABASE_DB_HOST  -> ex: aws-0-us-west-2.pooler.supabase.com
    SUPABASE_DB_PORT  -> ex: 5432 (ou 6543 se for transaction pooler)
    SUPABASE_DB_USER  -> ex: postgres.uvgcjkpyklxqtqnnunix
    SUPABASE_DB_PASSWORD -> a senha do banco, SEM codificar, literal mesmo
    SUPABASE_DB_NAME  -> geralmente "postgres"

IMPORTANTE: antes de rodar este script, rode o arquivo
supabase_protocolos_gemini.sql no SQL Editor do Supabase — ele recria a
tabela protocolos_saude com vetor de 768 dimensões.

Nota sobre o modelo: o modelo antigo (text-embedding-004) foi descontinuado
pela Google em 14/01/2026. O modelo atual é gemini-embedding-001, cuja
dimensão padrão é 3072, mas que suporta reduzir a saída via parâmetro
output_dimensionality (técnica Matryoshka Representation Learning) — aqui
pedimos 768 para manter compatibilidade com a tabela e ficar mais leve/
barato de armazenar e buscar.

Crie um arquivo .env (baseado no .env.example) assim, na mesma pasta:
    GEMINI_API_KEY=AIza...
    SUPABASE_DB_HOST=aws-0-us-west-2.pooler.supabase.com
    SUPABASE_DB_PORT=5432
    SUPABASE_DB_USER=postgres.uvgcjkpyklxqtqnnunix
    SUPABASE_DB_PASSWORD=suaSenhaLiteralComQualquerCaractereAqui#123
    SUPABASE_DB_NAME=postgres

Uso:
    python ingest_protocolos.py
"""

import json
import os
import sys
import time
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Carrega o .env localizado na raiz do projeto
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
load_dotenv(ROOT_DIR / ".env")

CHUNKS_FILE = BASE_DIR / "protocolos_chunks.json"
EMBEDDING_MODEL = "gemini-embedding-001"
OUTPUT_DIMENSIONS = 768  # precisa bater com o vector(768) da tabela


def main():
    gemini_key = os.environ.get("GEMINI_API_KEY")
    db_host = os.environ.get("SUPABASE_DB_HOST")
    db_port = os.environ.get("SUPABASE_DB_PORT", "5432")
    db_user = os.environ.get("SUPABASE_DB_USER")
    db_password = os.environ.get("SUPABASE_DB_PASSWORD")
    db_name = os.environ.get("SUPABASE_DB_NAME", "postgres")

    faltando = [
        nome
        for nome, valor in [
            ("GEMINI_API_KEY", gemini_key),
            ("SUPABASE_DB_HOST", db_host),
            ("SUPABASE_DB_USER", db_user),
            ("SUPABASE_DB_PASSWORD", db_password),
        ]
        if not valor
    ]
    if faltando:
        print(f"ERRO: defina no .env as variáveis faltando: {', '.join(faltando)}")
        sys.exit(1)

    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Carregados {len(chunks)} chunks de {CHUNKS_FILE}")

    client = genai.Client(api_key=gemini_key)

    conn = psycopg2.connect(
        host=db_host,
        port=db_port,
        user=db_user,
        password=db_password,
        dbname=db_name,
        sslmode="require",
    )
    cur = conn.cursor()

    inserted = 0
    for i, chunk in enumerate(chunks):
        content = chunk["content"]
        metadata = chunk["metadata"]

        # gera o embedding via Gemini (com retry simples em caso de rate limit)
        for tentativa in range(3):
            try:
                result = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=content,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=OUTPUT_DIMENSIONS,
                    ),
                )
                embedding = result.embeddings[0].values
                break
            except Exception as e:
                if tentativa == 2:
                    raise
                print(f"  tentativa {tentativa+1} falhou ({e}), aguardando 5s...")
                time.sleep(5)

        cur.execute(
            """
            insert into protocolos_saude (content, metadata, embedding)
            values (%s, %s, %s)
            """,
            (content, json.dumps(metadata), embedding),
        )
        inserted += 1
        print(f"[{i+1}/{len(chunks)}] inserido: {metadata['source']} (chunk {metadata['chunk_index']})")

    conn.commit()
    cur.close()
    conn.close()

    print(f"\nConcluído. {inserted} chunks inseridos em protocolos_saude.")


if __name__ == "__main__":
    main()