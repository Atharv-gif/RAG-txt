import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def load_documents(docs_path="docs"):
    """Load all text files from the docs directory."""

    if not os.path.exists(docs_path):
        raise FileNotFoundError(
            f"Directory {docs_path} does not exist. Please create it and add your files."
        )

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"autodetect_encoding": True}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(
            f"No text files found in {docs_path}. Please add some .txt files."
        )

    # Debug preview
    for i, doc in enumerate(documents[:2]):
        print(f"\n Document {i+1}:")
        print(f"Source: {doc.metadata['source']}")
        print(f"Content length: {len(doc.page_content)}")
        print(f"Preview: {doc.page_content[:100]}...")

    return documents
 

def main():
    print(" Starting ingestion pipeline...")

    # 1. Load documents
    documents = load_documents("docs")

    # 2. Chunking 
    text_splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    docs = text_splitter.split_documents(documents)
    print(f"\n🔹 Total chunks created: {len(docs)}")

    # 3. FREE Embeddings (HuggingFace)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 4. Store in Chroma DB
    db = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory="db"
    )


    print("\n Ingestion complete! Vector DB created in 'db/' folder.")


if __name__ == "__main__":
    main()