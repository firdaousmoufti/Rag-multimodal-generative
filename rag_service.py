"""Recherche dans l'index CLIP construit par le notebook."""
from functools import lru_cache
from pathlib import Path
import base64

from generation import generer_reponse

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def ressources():
    import chromadb
    import open_clip
    import torch
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    modele = modele.to(appareil).eval()
    collection = chromadb.PersistentClient(path=str(ROOT / "chroma_pdf")).get_collection("pdf_clip_vit_b32", embedding_function=None)
    return torch, appareil, modele, preprocess, open_clip.get_tokenizer("ViT-B-32"), collection


def consulter(question: str, type_resultat: str = "tous", k: int = 6, image_base64: str = "") -> dict:
    if not question.strip() or type_resultat not in ("tous", "texte", "image") or not 1 <= k <= 12:
        raise ValueError("Question non vide, type valide et k entre 1 et 12 requis.")
    from PIL import Image
    from io import BytesIO
    torch, appareil, modele, preprocess, tokenizer, collection = ressources()
    if not collection.count():
        raise ValueError("Index vide : exécutez d'abord les cellules d'indexation du notebook.")
    with torch.inference_mode():
        if image_base64:
            data = base64.b64decode(image_base64, validate=True)
            with Image.open(BytesIO(data)) as image:
                vecteur = modele.encode_image(preprocess(image.convert("RGB")).unsqueeze(0).to(appareil)).float()
        else:
            vecteur = modele.encode_text(tokenizer([question]).to(appareil)).float()
        vecteur = vecteur / vecteur.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    options = {} if type_resultat == "tous" else {"where": {"type": type_resultat}}
    resultats = collection.query(query_embeddings=vecteur.cpu().tolist(), n_results=min(k, collection.count()), include=["documents", "metadatas", "distances"], **options)
    sources = []
    for i, (identifiant, contenu, meta, distance) in enumerate(zip(resultats["ids"][0], resultats["documents"][0], resultats["metadatas"][0], resultats["distances"][0]), 1):
        chemin = Path(meta["source"])
        if not chemin.is_absolute():
            chemin = ROOT / chemin
        sources.append({"reference": f"S{i}", "id": identifiant, "contenu": contenu, "source": str(chemin), "type": meta["type"], "pdf": meta["pdf"], "page": meta["page"], "similarite": 1 - distance})
    reponse, utilisees, avertissements = generer_reponse(question, sources)
    return {"reponse": reponse, "sources": [{cle: s[cle] for cle in ("reference", "id", "type", "pdf", "page", "similarite")} for s in utilisees], "avertissements": avertissements}
