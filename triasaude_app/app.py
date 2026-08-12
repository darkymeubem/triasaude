"""
TriaSaúde - Interface conectada à infraestrutura real (Streamlit)
Chatbot de triagem de sintomas e encaminhamento a unidades de saúde (UBS, UPA, SAMU).

Esta versão conecta direto no MESMO banco Supabase usado pelo workflow n8n de
produção: faz busca por similaridade (RAG) na tabela protocolos_saude via
pgvector, e consulta a tabela unidades_saude para indicar a unidade mais
próxima. Usa a API do Google Gemini para embeddings e para a classificação
de risco (mesmo modelo usado no workflow n8n).
"""

import json
import os
import re
import unicodedata
from pathlib import Path

import psycopg2
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Carrega o .env localizado na raiz do projeto
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# ---------------------------------------------------------------------------
# Configuração da página
# ---------------------------------------------------------------------------
st.set_page_config(page_title="TriaSaúde", page_icon="🏥", layout="centered")

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768  # precisa bater com a tabela protocolos_saude
CHAT_MODEL = "gemini-flash-latest"

# ---------------------------------------------------------------------------
# Camada 1: checagem determinística de sinais de alerta (red flags)
# Mesma lista usada no node "Checagem Red Flags" do workflow n8n.
# ---------------------------------------------------------------------------
RED_FLAGS = [
    "dor no peito", "dor forte no peito", "aperto no peito",
    "falta de ar subita", "falta de ar forte", "nao consigo respirar",
    "desmaio", "perda de consciencia", "desmaiei",
    "convulsao", "convulsionando",
    "sangramento intenso", "sangramento que nao para", "sangramento incontrolavel",
    "formigamento em um lado do corpo", "boca torta", "fala enrolada",
    "dor de cabeca muito forte e subita", "pior dor de cabeca da vida",
    "engasgo",
    "overdose",
]

RED_FLAGS_PSIQUIATRICAS = [
    "tentativa de suicidio", "ideacao suicida", "quero morrer", "vou me matar", 
    "pensando em suicidio", "me matar", "tirar minha vida"
]


def normalizar(texto: str) -> str:
    texto = texto.lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return texto


def checar_red_flags(mensagem: str):
    texto = normalizar(mensagem)
    
    encontrados_psi = [rf for rf in RED_FLAGS_PSIQUIATRICAS if rf in texto]
    if encontrados_psi:
        return True, "psiquiatrica", encontrados_psi
        
    encontrados_clinicos = [rf for rf in RED_FLAGS if rf in texto]
    if encontrados_clinicos:
        return True, "clinica", encontrados_clinicos
        
    return False, None, []


NIVEL_TEXTO = {
    "vermelho": "EMERGÊNCIA — risco iminente de morte",
    "laranja": "MUITO URGENTE — potencial risco de morte, atendimento em até 10 min",
    "amarelo": "URGENTE — requer atendimento, sem risco imediato de morte",
    "verde": "POUCO URGENTE — pode aguardar atendimento em UBS",
    "azul": "NÃO URGENTE — orientação geral, procurar UBS quando conveniente",
}

SYSTEM_PROMPT_IA = """Você é um enfermeiro classificador de risco sênior, utilizando o Protocolo de Manchester e as diretrizes do Ministério da Saúde sobre Acolhimento e Classificação de Risco.
Seu objetivo é fazer a triagem (não o diagnóstico).

REGRAS DE CLASSIFICAÇÃO:
- VERMELHO (Emergência): Risco imediato de morte, choque, sangramento massivo (SAMU). Se ideação suicida clara/tentativa, orientar SAMU e CVV (188).
- LARANJA (Muito Urgente): Risco iminente de perda de função de órgãos ou gravidade (UPA).
- AMARELO (Urgente): Condição que pode se agravar, dor intensa, desidratação moderada (UPA).
- VERDE (Pouco Urgente): Condição aguda, não grave. Pode aguardar atendimento. Ex: diarreia ou vômito sem sinais de desidratação grave, febre baixa, dor leve/moderada (UBS).
- AZUL (Não Urgente): Condições crônicas, queixas antigas ou problemas muito simples (UBS).

ATENÇÃO: Avalie o quadro clínico real e filtre expressões exageradas do paciente (ex: "tô morrendo", "não acaba nunca", "pior dor do mundo" se não condizer com o sintoma base). Uma diarreia comum, sem relato de sangue, febre alta, confusão mental ou desmaio, deve ser classificada como VERDE ou AZUL, orientando hidratação e ida à UBS.
⚠️ Se o paciente relatar ideação suicida ou depressão severa com intenção ("quero morrer", "suicídio"), classifique IMEDIATAMENTE como VERMELHO, cite o CVV (ligue 188) na orientação e peça para ligar para o SAMU 192 ou buscar uma UPA/CAPS.

Responda SOMENTE em JSON válido, sem markdown, neste formato exato:
{"nivelRisco": "vermelho|laranja|amarelo|verde|azul", "tipoUnidade": "SAMU|UPA|UBS", "categoria": "string curta", "justificativa": "string curta explicando o critério clínico (cite o protocolo)", "orientacao": "string curta e empática"}
"""

NIVEL_PARA_UNIDADE = {"vermelho": "SAMU", "laranja": "UPA", "amarelo": "UPA", "verde": "UBS", "azul": "UBS"}


def get_secret(key, default=None):
    """Obtém um valor de st.secrets com fallback seguro quando secrets.toml não existir."""
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def get_config():
    """Carrega as configurações do .env ou de st.secrets de forma segura."""
    supabase_secrets = get_secret("supabase") or {}
    
    gemini_key = os.environ.get("GEMINI_API_KEY") or get_secret("GEMINI_API_KEY", "")
    db_host = os.environ.get("SUPABASE_DB_HOST") or supabase_secrets.get("host", "")
    db_port = os.environ.get("SUPABASE_DB_PORT") or supabase_secrets.get("port", "5432")
    db_user = os.environ.get("SUPABASE_DB_USER") or supabase_secrets.get("user", "")
    db_password = os.environ.get("SUPABASE_DB_PASSWORD") or supabase_secrets.get("password", "")
    db_name = os.environ.get("SUPABASE_DB_NAME") or supabase_secrets.get("dbname", "postgres")
    
    return {
        "gemini_key": gemini_key,
        "db_host": db_host,
        "db_port": db_port,
        "db_user": db_user,
        "db_password": db_password,
        "db_name": db_name,
    }


# ---------------------------------------------------------------------------
# Conexão com o Supabase (Postgres direto, mesma tabela usada pelo n8n)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_connection(host, port, user, password, dbname):
    return psycopg2.connect(
        host=host, port=port, user=user, password=password, dbname=dbname, sslmode="require"
    )


def buscar_protocolo_rag(conn, embedding, top_k=4):
    embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"
    with conn.cursor() as cur:
        cur.execute(
            "select content, metadata, similarity from match_protocolos_saude(%s::vector, %s)",
            (embedding_str, top_k),
        )
        rows = cur.fetchall()
    return [{"content": r[0], "metadata": r[1], "similarity": r[2]} for r in rows]


def buscar_unidade_mais_proxima(conn, tipo, bairro=None, lat=None, lon=None):
    query = """
        select cnes, nome, tipo, logradouro, numero, bairro, cep, telefone,
          case
            when %(lat)s is not null and %(lon)s is not null
              then earth_distance(ll_to_earth(latitude::float8, longitude::float8), ll_to_earth(%(lat)s, %(lon)s))
            else null
          end as distancia_metros
        from unidades_saude
        where tipo = %(tipo)s
          and (%(bairro)s is null or bairro ilike '%%' || %(bairro)s || '%%')
        order by
          case when %(lat)s is not null then 0 else 1 end,
          distancia_metros asc nulls last,
          nome asc
        limit 1
    """
    with conn.cursor() as cur:
        cur.execute(query, {"tipo": tipo, "bairro": bairro, "lat": lat, "lon": lon})
        row = cur.fetchone()
        if not row:
            return None
        cols = ["cnes", "nome", "tipo", "logradouro", "numero", "bairro", "cep", "telefone", "distancia_metros"]
        return dict(zip(cols, row))


# ---------------------------------------------------------------------------
# Gemini: embedding + classificação
# ---------------------------------------------------------------------------
def gerar_embedding(client, texto, task_type="RETRIEVAL_QUERY"):
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texto,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBEDDING_DIMENSIONS),
    )
    return result.embeddings[0].values


def classificar_com_gemini(client, mensagem, trechos_protocolo):
    contexto = "\n---\n".join(t["content"] for t in trechos_protocolo)
    resposta = client.models.generate_content(
        model=CHAT_MODEL,
        contents=f"Sintomas relatados: {mensagem}\n\nContexto de protocolo recuperado:\n{contexto}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT_IA,
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )
    return json.loads(resposta.text)


# ---------------------------------------------------------------------------
# Inicialização e Validação de Credenciais
# ---------------------------------------------------------------------------
cfg = get_config()
faltando = [
    k for k, v in [
        ("GEMINI_API_KEY", cfg["gemini_key"]),
        ("SUPABASE_DB_HOST", cfg["db_host"]),
        ("SUPABASE_DB_USER", cfg["db_user"]),
        ("SUPABASE_DB_PASSWORD", cfg["db_password"]),
        ("SUPABASE_DB_NAME", cfg["db_name"]),
    ] if not v
]

if faltando:
    st.error(f"⚠️ Variáveis de ambiente faltando no arquivo .env: {', '.join(faltando)}")
    st.stop()

try:
    conn = get_connection(cfg["db_host"], cfg["db_port"], cfg["db_user"], cfg["db_password"], cfg["db_name"])
    client = genai.Client(api_key=cfg["gemini_key"])
except Exception as e:
    st.error(f"Falha ao conectar aos serviços: {e}")
    st.stop()


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
st.title("🏥 TriaSaúde")
st.caption("Triagem inicial de sintomas — conectado ao banco real (Supabase + Gemini)")

with st.sidebar:
    st.header("Configurações")
    st.success("🟢 Conectado ao Supabase & Gemini")
    
    bairro = st.text_input("Seu bairro/região (opcional)", help="Usado para localizar a unidade de saúde mais próxima")
    
    if st.button("🗑️ Limpar conversa", use_container_width=True):
        st.session_state.mensagens = []
        st.rerun()
        
    st.divider()
    st.caption(
        "⚠️ **Demonstração acadêmica.** As orientações aqui não substituem "
        "avaliação médica presencial. Em caso de emergência real, ligue **192 (SAMU)**."
    )

if "mensagens" not in st.session_state:
    st.session_state.mensagens = [
        {
            "role": "assistant",
            "content": (
                "Olá! Sou o TriaSaúde. Me conte o que você está sentindo que eu "
                "te ajudo a entender a gravidade aproximada e pra onde procurar "
                "atendimento (UBS, UPA ou SAMU). Isso não substitui uma avaliação "
                "médica presencial."
            ),
        }
    ]

for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

entrada = st.chat_input("Descreva seus sintomas...")

if entrada:
    st.session_state.mensagens.append({"role": "user", "content": entrada})
    with st.chat_message("user"):
        st.markdown(entrada)

    with st.chat_message("assistant"):
        with st.spinner("Analisando..."):
            eh_red_flag, tipo_red_flag, termos = checar_red_flags(entrada)

            if eh_red_flag:
                if tipo_red_flag == "psiquiatrica":
                    resposta = (
                        "⚠️ **Atenção: Sua vida tem muito valor e você não está sozinho.**\n\n"
                        "Se você está em crise ou com pensamentos de suicídio, por favor, busque ajuda imediatamente:\n\n"
                        "📞 **Ligue 188 (CVV - Centro de Valorização da Vida)** - Atendimento gratuito, sigiloso e 24h.\n"
                        "🚑 **Ligue 192 (SAMU)** ou vá para uma UPA/Pronto Socorro se houver risco imediato.\n\n"
                        "_O TriaSaúde é um sistema de triagem clínica e não substitui o acolhimento profissional humano. Por favor, peça ajuda._"
                    )
                else:
                    resposta = (
                        "⚠️ **Pelos sintomas que você descreveu, isso pode ser uma emergência clínica grave.**\n\n"
                        "Ligue AGORA para o **SAMU (192)** ou vá ao pronto-socorro/UPA mais próximo. Não espere.\n\n"
                        "_Este chatbot não substitui atendimento médico._"
                    )
            else:
                try:
                    embedding = gerar_embedding(client, entrada)
                    trechos = buscar_protocolo_rag(conn, embedding, top_k=4)
                    classificacao = classificar_com_gemini(client, entrada, trechos)

                    nivel = classificacao.get("nivelRisco", "verde")
                    tipo_unidade = classificacao.get("tipoUnidade", NIVEL_PARA_UNIDADE.get(nivel, "UBS"))
                    orientacao = classificacao.get("orientacao") or classificacao.get("justificativa", "")

                    unidade = None
                    if tipo_unidade in ("UBS", "UPA"):
                        unidade = buscar_unidade_mais_proxima(conn, tipo_unidade, bairro=bairro or None)

                    partes = [f"**Classificação:** {NIVEL_TEXTO.get(nivel, nivel)}", "", orientacao]

                    if unidade:
                        partes += [
                            "",
                            f"**Unidade recomendada:** {unidade['nome']} ({unidade['bairro']})",
                            f"Endereço: {unidade['logradouro']}, {unidade['numero']}",
                            f"Telefone: {unidade.get('telefone') or 'não informado'}",
                        ]
                    elif tipo_unidade == "SAMU":
                        partes += ["", "**Ligue 192 (SAMU) imediatamente.**"]

                    with st.expander("Ver trechos de protocolo usados (RAG)"):
                        for t in trechos:
                            fonte = t["metadata"].get("source", "") if isinstance(t["metadata"], dict) else t["metadata"]
                            st.caption(f"Similaridade: {t['similarity']:.3f} — {fonte}")
                            st.text(t["content"][:300] + "...")

                    partes += ["", "_Esta orientação é preliminar e não substitui avaliação médica presencial._"]
                    resposta = "\n".join(partes)
                except Exception as e:
                    resposta = f"⚠️ Erro ao processar: {e}"

        st.markdown(resposta)

    st.session_state.mensagens.append({"role": "assistant", "content": resposta})
