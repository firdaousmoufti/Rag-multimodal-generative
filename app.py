"""Interface locale de test du RAG et de l'agent MCP."""
import asyncio
import base64
import streamlit as st

st.set_page_config(page_title="RAG multimodal", page_icon="📄")
st.title("RAG multimodal documentaire")
mode = st.radio("Mode", ["RAG direct", "Agent via MCP"], horizontal=True)
question = st.text_area("Votre question")
filtre = st.selectbox("Sources recherchées", ["tous", "texte", "image"])
image = st.file_uploader("Image de recherche facultative (RAG direct)", type=["png", "jpg", "jpeg", "webp"], disabled=mode != "RAG direct")
k = st.slider("Nombre de résultats", 1, 12, 6)
if st.button("Interroger", type="primary"):
    if not question.strip():
        st.warning("Saisissez une question.")
    else:
        try:
            with st.spinner("Recherche et génération en cours…"):
                if mode == "Agent via MCP":
                    from agent_mcp import interroger_agent
                    reponse = asyncio.run(interroger_agent(question + f"\nType de sources souhaité : {filtre}. Nombre de résultats : {k}."))
                    st.markdown(reponse)
                else:
                    from rag_service import consulter
                    sortie = consulter(question, filtre, k, base64.b64encode(image.getvalue()).decode() if image else "")
                    st.markdown(sortie["reponse"])
                    st.subheader("Sources transmises")
                    st.json(sortie["sources"])
                    for avertissement in sortie["avertissements"]:
                        st.warning(avertissement)
        except Exception as erreur:
            st.error(f"Impossible de traiter la demande : {erreur}")
