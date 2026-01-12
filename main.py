"""
RAG System with Role-Based Document Access Control
Production-ready implementation with department-based filtering
"""

from dotenv import load_dotenv
load_dotenv()

import getpass
import sys
from haystack import Document, Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.embedders import SentenceTransformersDocumentEmbedder, SentenceTransformersTextEmbedder
from haystack.components.builders import ChatPromptBuilder
from haystack.dataclasses import ChatMessage
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.utils import Secret

USERS = {
    "alice": {"password": "hr123", "departments": ["HR"]},
    "bob": {"password": "eng456", "departments": ["Engineering"]},
    "carol": {"password": "phys789", "departments": ["Physics"]},
    "david": {"password": "multi999", "departments": ["Engineering", "Physics"]},
    "admin": {"password": "admin000", "departments": []}
}

def login():
    """Authenticate user and return credentials"""
    print("\n" + "="*80)
    print("RAG SYSTEM LOGIN")
    print("="*80)
    
    for attempt in range(3):
        username = input("Username: ").strip()
        password = getpass.getpass("Password: ")
        
        if username in USERS and USERS[username]["password"] == password:
            departments = USERS[username]["departments"]
            role = "Admin" if not departments else f"User ({', '.join(departments)})"
            print(f"\nLogin successful. Welcome, {username} ({role})")
            return username, departments
        
        remaining = 2 - attempt
        if remaining > 0:
            print(f"Invalid credentials. {remaining} attempt(s) remaining.\n")
        else:
            print("Maximum login attempts exceeded. Exiting.")
            sys.exit(1)

def build_filter(departments):
    """Build Haystack filter from department list"""
    if not departments:
        return None
    
    if len(departments) == 1:
        return {"field": "meta.department", "operator": "==", "value": departments[0]}
    
    return {
        "operator": "OR",
        "conditions": [{"field": "meta.department", "operator": "==", "value": d} for d in departments]
    }

def setup_document_store():
    """Initialize document store with sample documents"""
    print("\n" + "="*80)
    print("INITIALIZING DOCUMENT STORE")
    print("="*80)
    
    docs = [
        Document(
            content=(
                "The HR department's position on renewable energy focuses on corporate responsibility, "
                "employee well-being, and long-term sustainability. HR supports company-wide renewable "
                "energy initiatives because they align with environmental values, improve employer branding, "
                "and contribute to a healthier workplace culture. HR policies encourage green benefits, "
                "remote work to reduce carbon footprints, and sustainability training for employees."
            ),
            meta={"title": "HR Policy on Renewable Energy and Sustainability", "department": "HR"}
        ),
        Document(
            content=(
                "The engineering department evaluates renewable energy from a technical and operational "
                "perspective. Engineers assess the feasibility of integrating solar panels, wind turbines, "
                "and energy storage systems into company infrastructure. Key considerations include system "
                "efficiency, scalability, maintenance requirements, grid integration, and overall cost-performance "
                "trade-offs when deploying renewable energy solutions."
            ),
            meta={"title": "Engineering Evaluation of Renewable Energy Systems", "department": "Engineering"}
        ),
        Document(
            content=(
                "From a physics perspective, renewable energy systems are governed by fundamental principles "
                "such as thermodynamics, electromagnetism, and quantum mechanics. Solar energy relies on the "
                "photoelectric effect, while wind energy is derived from fluid dynamics and kinetic energy transfer. "
                "Physicists analyze efficiency limits, energy conversion losses, and theoretical maximum outputs "
                "when studying renewable energy technologies."
            ),
            meta={"title": "Physics Principles Behind Renewable Energy", "department": "Physics"}
        )
    ]
    
    document_store = InMemoryDocumentStore()
    embedder = SentenceTransformersDocumentEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    embedder.warm_up()
    
    docs_with_embeddings = embedder.run(docs)
    document_store.write_documents(docs_with_embeddings["documents"])
    
    print(f"Loaded {document_store.count_documents()} documents")
    print("\nAvailable documents:")
    for i, doc in enumerate(document_store.filter_documents(), 1):
        print(f"  {i}. [{doc.meta['department']}] {doc.meta['title']}")
    
    return document_store

def setup_pipeline(document_store):
    """Build the RAG pipeline"""
    print("\n" + "="*80)
    print("BUILDING RAG PIPELINE")
    print("="*80)
    
    text_embedder = SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    retriever = InMemoryEmbeddingRetriever(document_store=document_store)
    prompt_builder = ChatPromptBuilder(template=[
        ChatMessage.from_user(
            "Given the following information, answer the question.\n\n"
            "Context:\n{% for document in documents %}{{ document.content }}\n{% endfor %}\n"
            "Question: {{question}}\nAnswer:"
        )
    ])
    # llm = OpenAIChatGenerator(
    #     api_key=Secret.from_env_var("GROQ_API_KEY"),
    #     model="llama-3.3-70b-versatile",
    #     api_base_url="https://api.groq.com/openai/v1"
    # )

    llm = HuggingFaceLocalGenerator(model="HuggingFaceH4/zephyr-7b-beta",
                                      task="text2text-generation",
                                      generation_kwargs={
                                        "max_new_tokens": 100,
                                        "temperature": 0.9,
                                        })
    
    pipeline = Pipeline()
    pipeline.add_component("text_embedder", text_embedder)
    pipeline.add_component("retriever", retriever)
    pipeline.add_component("prompt_builder", prompt_builder)
    pipeline.add_component("llm", llm)
    
    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "prompt_builder.documents")
    pipeline.connect("prompt_builder.prompt", "llm.messages")
    
    print("Pipeline ready")
    return pipeline

def run_query_loop(pipeline, username, departments):
    """Interactive query interface with role-based filtering"""
    filter_config = build_filter(departments)
    role = "Admin (All Departments)" if not departments else f"{', '.join(departments)}"
    
    print("\n" + "="*80)
    print(f"QUERY INTERFACE - Logged in as: {username}")
    print(f"Access Level: {role}")
    print("="*80)
    print("\nType your question or 'quit' to exit")
    print("="*80)
    
    while True:
        print("\n" + "-"*80)
        question = input("\nQuestion: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\nLogging out. Goodbye.")
            break
        
        if not question:
            continue
        
        params = {
            "text_embedder": {"text": question},
            "prompt_builder": {"question": question}
        }
        
        if filter_config:
            params["retriever"] = {"filters": filter_config}
        
        try:
            print("\nSearching documents...")
            response = pipeline.run(params, include_outputs_from={"retriever", "llm"})
            
            answer = response['llm']['replies'][0].text
            retrieved_docs = response['retriever']['documents']
            
            print("\n" + "="*80)
            print("ANSWER")
            print("="*80)
            print(answer)
            
            print("\n" + "="*80)
            print(f"RETRIEVED DOCUMENTS ({len(retrieved_docs)})")
            print("="*80)
            
            if retrieved_docs:
                for i, doc in enumerate(retrieved_docs, 1):
                    title = doc.meta.get("title", "Untitled")
                    dept = doc.meta.get("department", "Unknown")
                    preview = doc.content[:150] + "..." if len(doc.content) > 150 else doc.content
                    print(f"\n{i}. [{dept}] {title}")
                    print(f"   {preview}")
            else:
                print("\nNo documents found matching your query and access level.")
            
        except Exception as e:
            print(f"\nError processing query: {e}")

def main():
    """Application entry point"""
    print("\n" + "="*80)
    print("DEPARTMENT-BASED RAG SYSTEM")
    print("Secure Document Retrieval with Role-Based Access Control")
    print("="*80)
    
    username, departments = login()
    document_store = setup_document_store()
    pipeline = setup_pipeline(document_store)
    run_query_loop(pipeline, username, departments)

if __name__ == "__main__":
    main()