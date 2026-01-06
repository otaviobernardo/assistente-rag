import streamlit as st
from rag import criar_rag

# Configuração da página
st.set_page_config(
    page_title="RAG Corporativo",
    page_icon="🤖",
    layout="centered"
)


st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 36px;
        font-weight: bold;
    }
    .subtitle {
        text-align: center;
        color: #888;
        margin-bottom: 30px;
    }
    .resposta-box {
        background-color: #1e1e1e;
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        border: 1px solid #333;
    }
</style>
""", unsafe_allow_html=True)


st.markdown('<div class="main-title">🤖 Assistente Interno da empresa XYZ</div>', unsafe_allow_html=True)



@st.cache_resource
def carregar_rag():
    return criar_rag()

rag_chain = carregar_rag()


pergunta = st.text_input(
    "Digite sua pergunta:",
    placeholder="Ex: Qual é o processo para solicitação de férias?"
)


if st.button("🔎 Perguntar"):
    if not pergunta.strip():
        st.warning("Digite uma pergunta válida.")
    else:
        with st.spinner("Consultando a base de conhecimento..."):
            resposta = rag_chain.invoke(pergunta)

        st.markdown("### Resposta")
        st.markdown(
            f'<div class="resposta-box">{resposta}</div>',
            unsafe_allow_html=True
        )
