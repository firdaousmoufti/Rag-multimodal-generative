"""Serveur MCP local : sépare le RAG de son client agent."""
from mcp.server.fastmcp import FastMCP
from rag_service import consulter

serveur = FastMCP("RAG multimodal", host="127.0.0.1", port=8000)


@serveur.tool()
def consulter_pdf(question: str, type_resultat: str = "tous", k: int = 6, image_base64: str = "") -> dict:
    """Recherche dans les PDF indexés et répond avec les sources. Type : tous, texte ou image. Image de requête optionnelle encodée en base64."""
    return consulter(question, type_resultat, k, image_base64)


if __name__ == "__main__":
    serveur.run(transport="streamable-http")
