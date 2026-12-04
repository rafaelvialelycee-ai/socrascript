import os
import re
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

def obtenir_modele_disponible():
    try:
        res = client.models.list()
        modeles_dispos = [m.id for m in res.data]
        prioritaires = [
            "openai/gpt-oss-20b",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "llama3-8b-8192",
            "gemma2-9b-it"
        ]
        for p in prioritaires:
            if p in modeles_dispos:
                return p
        valides = [m for m in modeles_dispos if not any(k in m for k in ["whisper", "guard", "audio", "orpheus", "canopy", "tts", "vision"])]
        if valides:
            return valides[0]
    except Exception as e:
        print(f"Erreur détection modèles : {e}")
    return "llama-3.1-8b-instant"

def decouper_texte(texte, taille=450, chevauchement=100):
    morceaux = []
    debut = 0
    while debut < len(texte):
        morceaux.append(texte[debut:debut + taille])
        debut += taille - chevauchement
    return morceaux

def charger_pdfs(dossier="cours_pdf"):
    chunks = []
    if not os.path.exists(dossier):
        return chunks
    for racine, _, fichiers in os.walk(dossier):
        for f in fichiers:
            if f.lower().endswith(".pdf"):
                chemin = os.path.join(racine, f)
                try:
                    reader = PdfReader(chemin)
                    for page in reader.pages:
                        txt = page.extract_text() or ""
                        txt = re.sub(r"\s+", " ", txt).strip()
                        if txt:
                            chunks.extend(decouper_texte(txt))
                except Exception as e:
                    print(f"Erreur lecture {f} : {e}")
    return chunks

print("Chargement des PDF...")
chunks = charger_pdfs("cours_pdf")
tokenized_corpus = [re.findall(r"\w+", c.lower()) for c in chunks]
bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
print(f"Index prêt : {len(chunks)} passages chargés.")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class QuizRequest(BaseModel):
    question: str
    options: list[str]

@app.get("/")
async def health_check():
    return {"status": "online", "passages_indexes": len(chunks)}

@app.post("/solve")
async def solve_quiz(req: QuizRequest):
    context = ""
    if bm25:
        requete_recherche = f"{req.question} {' '.join(req.options)}"
        tokens = re.findall(r"\w+", requete_recherche.lower())
        top_passages = bm25.get_top_n(tokens, chunks, n=6)
        context = "\n\n---\n\n".join(top_passages)

    prompt = f"""Tu es un expert en résolution de QCM universitaires.

EXTRAITS DU COURS :
{context}

QUESTION :
{req.question}

CHOIX DISPONIBLES :
{chr(10).join([f"{i+1}. {opt}" for i, opt in enumerate(req.options)])}

CONSIGNES :
1. Cherche la règle exacte dans les extraits du cours ci-dessus (attention aux seuils chiffrés, délais en mois, pourcentages et exceptions).
2. Si les extraits ne couvrent pas la question, utilise tes connaissances académiques strictes.
3. Réponds UNIQUEMENT par le NUMÉRO du bon choix (ex: 1, 2, 3 ou 4). Aucun autre texte."""

    modele = obtenir_modele_disponible()
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=modele,
        temperature=0.0
    )

    return {"answer": response.choices[0].message.content.strip()}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
    
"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"