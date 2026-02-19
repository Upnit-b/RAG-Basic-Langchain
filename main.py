from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


def main():
    loader = PyPDFLoader("audit.pdf")
    documents = loader.load()
    # print(documents[0].metadata)

    # split documents in chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    # create the split document chunks
    docs = text_splitter.split_documents(documents)
    # print(len(docs)) #87 chunks produced

    # create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-miniLM-L6-v2"
    )

    # store embeddings in vector database
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="rag_collection"
    )

    # retriever object
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 2, "lambda_mult": 0.5},
    )

    #initialize LLM
    llm = ChatGroq(model="meta-llama/llama-4-maverick-17b-128e-instruct")

    # create prompt template
    prompt = PromptTemplate(
        template="""
        You are an AI assistant. Use the following context to answer the question.
        If the answer is not in the context, say you don't know.

        context: {context}

        question: {question}
        """,
        input_variables=["context", "question"]
    )

    # Output parser
    parser = StrOutputParser()

    # Build a RAG chain
    def format_docs(docs):
        doc_string = ""
        for doc in docs:
            doc_string += doc.page_content + "\n\n"
        return doc_string

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": lambda x:x
        } | prompt | llm | parser
    )

    # user question
    query = "Which year financial statements does this document have? Answer in less than 50 words."

    response = rag_chain.invoke(query)
    print(response)



if __name__ == "__main__":
    main()
