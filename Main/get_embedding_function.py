# from langchain_community.embeddings.ollama import OllamaEmbeddings
from langchain_community.embeddings import TensorflowHubEmbeddings
# from langchain_community.embeddings.spacy_embeddings import SpacyEmbeddings
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
# from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings
# from langchain_community.embeddings import JinaEmbeddings


def get_embedding_function():
    # embeddings = OllamaEmbeddings(model="nomic-embed-text")
    # embeddings = TensorflowHubEmbeddings()
    # embeddings = SpacyEmbeddings(model_name="it_core_news_lg")
    model_name = 'BAAI/bge-large-en-v1.5'
    # model_name ="jinaai/jina-embeddings-v2-small-en"
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {"normalize_embeddings": True}
    embeddings = HuggingFaceBgeEmbeddings(
        model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
    )

    # embeddings = HuggingFaceInferenceAPIEmbeddings(
    # api_key=inference_api_key, model_name=model_name
    # )

    # embeddings = JinaEmbeddings(
    #     jina_api_key=jina_api, model_name="jina-embeddings-v2-base-en"
    # )
    return embeddings

