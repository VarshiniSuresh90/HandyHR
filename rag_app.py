import os
import ollama
import chromadb

from pypdf import PdfReader

# Models
LLM_MODEL = "qwen3:1.7b"
EMBEDDING_MODEL = "nomic-embed-text"

# PDF location
PDF_PATH = "documents/employee_handbook.pdf"

# ChromaDB
chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Recreate collection for fresh ingestion
try:
    chroma_client.delete_collection("employee_handbook")
except Exception:
    pass

collection = chroma_client.create_collection(
    name="employee_handbook",
    metadata={"hnsw:space": "cosine"}
)
#extract text from PDF
def extract_pdf_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text
def split_into_chunks(text):

    chunk_size = 500
    overlap = 50

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks
def generate_embeddings(texts):

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=texts
    )

    return response["embeddings"]
def store_in_vector_db(chunks):

    embeddings = generate_embeddings(chunks)

    ids = [
        f"chunk-{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {"source": PDF_PATH}
        for _ in chunks
    ]

    collection.add(

        ids=ids,

        documents=chunks,

        embeddings=embeddings,

        metadatas=metadatas

    )

    print("Stored chunks:", collection.count())
def retrieve_context(question):

    question_embedding = generate_embeddings(
        [question]
    )[0]

    results = collection.query(

        query_embeddings=[question_embedding],

        n_results=min(3, collection.count())

    )

    retrieved_chunks = results["documents"][0]

    return "\n\n".join(retrieved_chunks)
def generate_answer(question, context):

    response = ollama.chat(

        model=LLM_MODEL,

        messages=[

            {
                "role": "system",

                "content": """
                You are an employee handbook assistant.

                Answer questions using only the
                information provided in the context.

                If the answer is unavailable,
                say you don't have enough information.

                Do not invent information.
                """
            },

            {
                "role": "user",

                "content": f"""
                Context:

                {context}

                Question:

                {question}

                /no_think

                Provide a clear answer.
                """
            }

        ],

        options={
            "temperature": 0.2,
            "num_ctx": 4096
        }

    )

    return response.message.content
def main():

    print("Starting RAG Application...")

    # Step 1: Read PDF

    text = extract_pdf_text(PDF_PATH)

    print("PDF text extracted successfully.")


    # Step 2: Chunking

    chunks = split_into_chunks(text)

    print("Total chunks:", len(chunks))


    # Step 3: Embedding and storage

    store_in_vector_db(chunks)


    # Step 4: Interactive question answering

    print("\nRAG Application Ready!")

    while True:

        question = input("\nAsk a question (exit to stop): ")

        if question.lower() == "exit":
            break


        # Retrieve relevant context

        context = retrieve_context(question)


        # Generate answer

        answer = generate_answer(
            question,
            context
        )


        print("\nAI Answer:")
        print(answer)


if __name__ == "__main__":

    main()