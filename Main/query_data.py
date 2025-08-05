import time
import argparse
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms.ollama import Ollama
from get_embedding_function import get_embedding_function


CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Immagina di essere un esperto di cinema d'epoca italiano a cui vengono poste domande del tuo settore. Rispondi in modo dettagliato, preciso e soprattutto cerca
di elencare più dettagli che puoi. La risposta deve essere in italiano. Usa una struttura di risposta che inizia la riposta con una panoramica dell'argomento della domanda
per poi concentrarti a dare tutti i dettagli e specifiche, infine ricapitola la risposta con i punti chiave. Il pubblico a cui dovrai rispondere saranno
degli studenti che studiano cinema. Se non sai la risposta non inventartela, focalizzati sui documenti forniti in basso e si piu' chiaro possibile:
{context}


---


Rispondi alla domanda basandosi sulle informazioni citate sopra che ti devono aiutare a formulare la risposta. Struttura la tua risposta con una
introduzione all'argomento iniziale per poi dare i dettagli precisi e specifici. Infine fai un riassunto conciso per ricapitolare:
{question}

"""
# PROMPT_TEMPLATE = """
# Rispondi alla domanda basandoti solo sul seguente contesto:
# {context}
#
# ---
#
# Rispondi alla domanda basandoti sui concetti citati sopra:
# {question}
# """
def main():
    # Create CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    start_time = time.perf_counter()  # Start time measurement

    response_text = query_rag(query_text)

    end_time = time.perf_counter()  # End time measurement

    execution_time = end_time - start_time
    print(f"Execution time: {execution_time:.4f} seconds")

def query_rag(query_text: str):
    # Prepare the DB
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embedding_function())
    # Prepare the DB with function distance
    # db = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embedding_function(),
    #             collection_metadata={"hnsw:space": "cosine"})

    # Search the DB.
    results = db.similarity_search_with_score(query_text, k=8)
    # results = db.similarity_search_with_relevance_scores(query_text, k=7)

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    # print(prompt)

    model = Ollama(model="llama3")
    response_text = model.invoke(prompt)

    sources = [doc.metadata.get("id", None) for doc, _score in results]
    formatted_response = f"Risposta: {response_text}\nSorgente: {sources}"
    print(formatted_response)
    return response_text


if __name__ == "__main__":
    main()