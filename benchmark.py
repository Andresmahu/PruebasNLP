# benchmark.py
import yaml
import os
from dotenv import load_dotenv
from src.rag_engines import ChromaRAG, Neo4jRAG

load_dotenv()

# Cargar config
with open("config/settings.yaml", 'r') as f:
    config = yaml.safe_load(f)


def main():
    print("--- INICIANDO MOTORES RAG ---")

    # 1. Iniciar RAG Vectorial
    rag_chroma = ChromaRAG(config)

    # 2. Iniciar RAG Grafo
    rag_neo4j = Neo4jRAG(config, os.getenv("NEO4J_PASSWORD"))

    # 3. Definir preguntas de prueba (Benchmarking)
    preguntas = [
        "What happened in Brazil in 1999?",  # Pregunta de hechos/relaciones
        "Show me charts about demographics",  # Pregunta abstracta/visual
        "Who is Bill Clinton?"  # Pregunta de entidad simple
    ]

    print("\n=== COMIENZA EL ROUND: CHROMA VS NEO4J ===\n")

    for pregunta in preguntas:
        print(f"❓ PREGUNTA: {pregunta}")
        print("-" * 60)

        # --- ROUND CHROMA ---
        contexto_chroma = rag_chroma.retrieve(pregunta)
        print(f"🔵 [Chroma DB] Recuperó {len(contexto_chroma)} documentos:")
        for i, doc in enumerate(contexto_chroma):
            print(f"   {i + 1}. {doc[:100]}...")  # Muestra solo primeros 100 caracteres

        print("-" * 30)

        # --- ROUND NEO4J ---
        contexto_neo4j = rag_neo4j.retrieve(pregunta)
        print(f"🟠 [Neo4j Graph] Recuperó {len(contexto_neo4j)} documentos:")
        if not contexto_neo4j:
            print("   (No encontró conexiones en el grafo)")
        for i, doc in enumerate(contexto_neo4j):
            print(f"   {i + 1}. {doc[:100]}...")

        print("=" * 60 + "\n")

    rag_neo4j.close()


if __name__ == "__main__":
    main()