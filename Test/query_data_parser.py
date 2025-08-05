import argparse
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms.ollama import Ollama
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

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


def main():
    # Create CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text
    query_rag(query_text)


def query_rag(query_text: str):
    # Prepare the DB.
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embedding_function(), collection_metadata={"hnsw:space": "cosine"})

    # Search the DB.
    results = db.similarity_search_with_score(query_text, k=7)
    # results = db.similarity_search_with_relevance_scores(query_text, k=7)

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    # print(prompt)

    model = Ollama(model="llama3.1")
    response_text = model.invoke(prompt)

    sources = [doc.metadata.get("id", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)
    return response_text


def get_embedding_function():
    model_name = 'BAAI/bge-large-en-v1.5'
    model_kwargs = {'device': 'cpu'}
    # model_kwargs = {'device': 'cuda'}
    encode_kwargs = {"normalize_embeddings": True}
    embeddings = HuggingFaceBgeEmbeddings(
        model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
    )
    return embeddings


if __name__ == "__main__":
    main()