import chromadb
import sqlite3
from langchain_community.vectorstores import Chroma
from get_embedding_function import get_embedding_function

#  ['data/Audio_Video_1972_03.pdf:3:21', 'data/Audio_Video_1972_03.pdf:3:20',
#  'data/Audio_Video_1972_06.pdf:3:8', 'data/Audio_Video_1972_03.pdf:3:19', 'data/Audio_Video_1972_05.pdf:2:9']
# chroma_client = chromadb.Client()
# collection = chroma_client.list_collections()
# collection = chroma_client.get_collection(name="langchain", embedding_function=get_embedding_function())
# existing_items = db.get(include=["collections"])  # embeddings, documents, metadatas, uris, data
# collections = db._collection(name="langchain")

CHROMA_PATH = "chroma"

def main():

    return query_retrival(['data/Audio_Video_1972_03.pdf:0:0', 'data/Audio_Video_1972_03.pdf:3:21', 'data/Audio_Video_1972_03.pdf:3:20', 'data/Audio_Video_1972_06.pdf:3:8', 'data/Audio_Video_1972_03.pdf:3:19', 'data/Audio_Video_1972_05.pdf:2:9'])


def query_retrival(list_source):
    # Load the existing database.
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embedding_function()
    )
    source_retrive = []

    for item in list_source:
        existing_items = db.get(ids=[item])
        source_retrive.append(existing_items)
        print(f"{existing_items}\n")
    return source_retrive


if __name__ == "__main__":
        main()

