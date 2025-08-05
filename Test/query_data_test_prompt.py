from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms.ollama import Ollama
from get_embedding_function import get_embedding_function


# def main():
#     promptType = "Precisa"
#     question = "domanda 4"
#     engine = "BAAI"
#     argument = "Produzione"
#     context = [{"user": "domanda 1"}, {"bot": "risposta 1"}, {"user": "domanda 2"}, {"bot": "risposta 2"},{"user":"domanda 3"},{"bot":"riposta 3"}]
#     response = query_rag(promptType,question,engine,argument,context)

def query_chatbot(promptType, question, engine, argument, context):
    # rispondo alla domanda
    answer, sources = query_rag(promptType, question, engine, argument, context)

    response_dict = {
        "answer": answer,
        "sources": sources
    }

    return response_dict


def query_rag(promptType: str, question: str, engine: str, argument: str, context: list):
    CHROMA_BASE = "chroma"
    PROMPT_TEMPLATE = get_prompt(promptType)

    # Prepare the DB.
    embedding_function = get_embedding_function(engine)
    CHROMA_PATH = CHROMA_BASE + "_" + engine + "_" + argument
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Search the DB.
    results = db.similarity_search_with_score(question, k=5)

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    # Format the context in the desired format
    formatted_context = format_context(context)

    prompt = prompt_template.format(context=context_text, question=question, history=formatted_context)
    # prompt = prompt_template.format(context=context_text, question=question, history=context)
    # print(prompt)


    return prompt


def format_context(context):
    formatted_context = []
    for item in context:
        if "user" in item:
            formatted_context.append(f"user: {item['user']}")
        else:
            formatted_context.append(f"bot: {item['bot']}")
    print(formatted_context)
    return "\n\t".join(formatted_context)


# def query_retrival(list_source):
#     CHROMA_BASE = "chroma"
#     # Load the existing database.
#     db = Chroma(
#         persist_directory=CHROMA_BASE, embedding_function=get_embedding_function()
#     )
#     source_retrive = []
#
#     for item in list_source:
#         existing_items = db.get(ids=[item])
#         source_retrive.append(existing_items)
#         print(f"{existing_items}\n")
#     return source_retrive


def get_prompt(promptType):
    if promptType == "Precisa":
        PROMPT_TEMPLATE = """
        Immagina di essere un esperto di cinema d'epoca italiano a cui vengono poste domande del tuo settore. Rispondi in modo dettagliato, preciso e soprattutto cerca
        di elencare più dettagli che puoi. La risposta deve essere in italiano. Usa una struttura di risposta che inizia la riposta con una panoramica dell'argomento della domanda
        per poi concentrarti a dare tutti i dettagli e specifiche, infine ricapitola la risposta con i punti chiave. Il pubblico a cui dovrai rispondere saranno
        degli studenti che studiano cinema. Se non sai la risposta non inventartela, focalizzati sui documenti forniti in basso e si piu' chiaro possibile:
        {context}


        ---
        Domande precendete dell'utente:
        {history}

        Rispondi alla domanda basandosi sulle informazioni citate sopra che ti devono aiutare a formulare la risposta. Struttura la tua risposta con una
        introduzione all'argomento iniziale per poi dare i dettagli precisi e specifici. Infine fai un riassunto conciso per ricapitolare:
        {question}

        """
    elif promptType == "Estesa/Generica":
        PROMPT_TEMPLATE = """
        Immagina di essere un esperto di cinema d'epoca italiano a cui vengono poste domande del tuo settore. Rispondi in modo dettagliato, preciso e soprattutto non
        tralasciare dettagli. La risposta deve essere chiara ed in italiano. Il pubblico a cui dovrai rispondere saranno degli studenti che studiano il tuo campo
        d'interesse. Se non sai la risposta non inventartela, focalizzati sui documenti forniti in basso e si piu' chiaro possibile:
        {context}


        ---
        Cronologia della Chat:
        {history}


        Rispondi alla domanda basandoti sulle informazioni citate sopra che ti devono aiutare a formulare la risposta cosi' da non inventartela:
        {question}
        """

    return PROMPT_TEMPLATE

# if __name__ == "__main__":
#     main()
