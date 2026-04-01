from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_groq import ChatGroq
import os

def build_qa(vector_db):

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.7
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_db.as_retriever()
    )

    return qa_chain