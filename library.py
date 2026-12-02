%pip install -qU langchain langchain-community langchain-text-splitters langchain-google-genai faiss-cpu
import streamlit as st
import google.generativeai as genai

import os
from langchain_core.documents import Document; from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS; from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser; from langchain_core.runnables import RunnablePassthrough
if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"): os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
print("Gemini API key configured:", bool(os.getenv("GOOGLE_API_KEY")))

docs = [
    Document(
        page_content=(
            "Title: The Guide | Author: R.K. Narayan | Genre: Classic Fiction. "
            "Set in the fictional town of Malgudi, this novel follows Raju, a tour guide "
            "who transforms into a spiritual guru. Suitable for general adult readers."
        ),
        metadata={
            "doc_id": "BOOK-001",
            "category": "catalogue",
            "title": "The Guide",
            "author": "R.K. Narayan",
            "genre": "Classic Fiction",
            "available": True,
            "shelf": "A1"
        }
    ),
    Document(
        page_content=(
            "Title: Wings of Fire | Author: A.P.J. Abdul Kalam | Genre: Autobiography. "
            "An inspiring account of Dr. Kalam's early life in Rameswaram and his journey "
            "in Indian space and missile research. Popular with students and young adults."
        ),
        metadata={
            "doc_id": "BOOK-002",
            "category": "catalogue",
            "title": "Wings of Fire",
            "author": "A.P.J. Abdul Kalam",
            "genre": "Autobiography",
            "available": True,
            "shelf": "B2"
        }
    ),
    Document(
        page_content=(
            "Title: The Blue Umbrella | Author: Ruskin Bond | Genre: Children's Fiction. "
            "A heartwarming story set in a Himachal village about young Binya and her prized "
            "blue silk umbrella. Ideal for ages 8–12."
        ),
        metadata={
            "doc_id": "BOOK-003",
            "category": "catalogue",
            "title": "The Blue Umbrella",
            "author": "Ruskin Bond",
            "genre": "Children's Fiction",
            "available": True,
            "shelf": "C1"
        }
    ),
    Document(
        page_content=(
            "Title: Feluda's Last Case | Author: Satyajit Ray | Genre: Mystery / Detective Fiction. "
            "A collection of classic detective stories featuring sleuth Pradosh C. Mitter (Feluda) "
            "and his cousin Topshe solving mysteries across India."
        ),
        metadata={
            "doc_id": "BOOK-004",
            "category": "catalogue",
            "title": "Feluda's Last Case",
            "author": "Satyajit Ray",
            "genre": "Mystery",
            "available": False,
            "shelf": "A4"
        }
    ),
    Document(
        page_content=(
            "Title: Atomic Habits | Author: James Clear | Genre: Self-Help / Non-Fiction. "
            "A practical framework for building good habits and breaking bad ones through small, "
            "incremental daily changes."
        ),
        metadata={
            "doc_id": "BOOK-005",
            "category": "catalogue",
            "title": "Atomic Habits",
            "author": "James Clear",
            "genre": "Self-Help",
            "available": True,
            "shelf": "B1"
        }
    ),

    # --- Library Support & Policy Documents ---
    Document(
        page_content=(
            "Library Timings & Location: The community library is open Tuesday to Sunday, "
            "9:30 AM to 7:00 PM. Closed on Mondays and public holidays."
        ),
        metadata={
            "doc_id": "FAQ-001",
            "category": "support_policy",
            "topic": "timings"
        }
    ),
    Document(
        page_content=(
            "Borrowing Rules & Membership: Members can borrow up to 2 books at a time for 14 days. "
            "Membership is free with a valid local ID proof. Late returns incur a ₹5/day fine."
        ),
        metadata={
            "doc_id": "FAQ-002",
            "category": "support_policy",
            "topic": "borrowing"
        }
    ),]

splitter = RecursiveCharacterTextSplitter(chunk_size=220, chunk_overlap=30)
chunks = splitter.split_documents(docs)
print("Original documents:", len(docs))
print("Chunks created:", len(chunks))
print("\nFirst chunk preview:\n", chunks[0].page_content)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = FAISS.from_documents(chunks, embeddings)
print("Vector store created successfully.")
print("Stored chunks:", len(chunks))
print("Vector store type:", type(vectorstore).__name__)

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
question = "Why might my charging session stop after a few minutes?"
retrieved_docs = retriever.invoke(question)
for i, doc in enumerate(retrieved_docs, 1):
    print(f"Result {i} | Source: {doc.metadata.get('doc_id')}")
    print(doc.page_content, "\n")

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
prompt = ChatPromptTemplate.from_template("""You are the Community Library Book-Finder Assistant. Answer visitor questions using ONLY the provided Support Knowledge Documents.
Rules:
1. If the requested book is NOT in the provided documents, clearly state that it is not available in the current library records.
2. Never invent or recommend books that are not explicitly listed in the provided documents.
3. If another book in the provided documents matches the same genre, author, or reading level, mention it as an alternative; otherwise, ask if they would like to try another title, author, or genre.
4. Keep responses concise, helpful, and grounded strictly in the provided context.
\nContext:\n{context}\nQuestion: {question}""")
def format_docs(items):
    return "\n\n".join(item.page_content for item in items)
rag_chain = ({"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser())
print("RAG chain is ready.")

question = "Do you have any mystery books?"
answer = rag_chain.invoke(question)
print("QUESTION:", question)
print("\nGEMINI ANSWER:\n", answer)
print("\nRETRIEVED SOURCES:")
for doc in retriever.invoke(question):
    print("-", doc.metadata.get("doc_id"))

question = "Looking for something for a 10-year-old."
answer = rag_chain.invoke(question)
print("QUESTION:", question)
print("\nGEMINI ANSWER:\n", answer)
print("\nRETRIEVED SOURCES:")
for doc in retriever.invoke(question):
    print("-", doc.metadata.get("doc_id"))





print("Knowledge documents created:", len(docs))
