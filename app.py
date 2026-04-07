import os 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from transformers import pipeline


def main():
    print(" YOUR RAG IS READY!, TYPE 'EXIT' TO QUIT ")


    # Load embeddings 
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load vector database 
    db = Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )

    retriever = db.as_retriever(search_kwargs={"k": 3})

    #Load free LLM
    generator = pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    )

    #chat loop
    while True:
        query = input("\n Your question: ")

        if query.lower() == "exit":
            break

        #retrieve relevant chunks
        docs = retriever.invoke(query)
        
        #safe extraction
        context = ""
        for doc in docs:
            if hasattr(doc,"page_content"):
                context += doc.page_content + "\n"


        prompt = f"""
        Answer ONLY using the context below.
        If the answer is not present, say "Not in notes".

        Context:
        {context}

        Question: {query}
        """

        #generate answer
        response = generator(prompt, max_new_tokens=200)
        print(f"\n Answer: {response[0]['generated_text']}")

if __name__ == "__main__":
    main()
