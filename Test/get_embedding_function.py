import getpass
import os
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_openai import OpenAIEmbeddings

def get_embedding_function(engine):
    if engine == "OpenAi":

        os.environ["OPENAI_API_KEY"] = getpass.getpass()
        model_name = "OpenAi" # to do aggiorna nome modello
        embeddings = OpenAIEmbeddings(model=model_name)

    elif engine == "BAAI":

        model_name = 'BAAI/bge-large-en-v1.5'
        model_kwargs = {'device': 'cpu'}
        encode_kwargs = {"normalize_embeddings": True}
        embeddings = HuggingFaceBgeEmbeddings(
            model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
        )

    return embeddings