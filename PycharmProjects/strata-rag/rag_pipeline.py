import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

embeddings = OpenAIEmbeddings()

def chunk_documents(docs, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    return chunks


# Load first PDF
bc_loader = PyPDFLoader("data/Full Multi - Strata Property Act.pdf")
bc_docs =  bc_loader.load()# what method loads the documents?

# Load second PDF
strata_loader = PyPDFLoader("data/KAS284 Bylaws.pdf")
strata_docs = strata_loader.load()# same method

# Add source metadata to each document
for doc in bc_docs:
    doc.metadata["source_type"] = "bc_legislation"

for doc in strata_docs:
    doc.metadata["source_type"] = "my_strata_bylaws"

# Combine all documents
all_docs = strata_docs + bc_docs
chunks_1000 = chunk_documents(all_docs, 1000, 200)
chunks_500 = chunk_documents(all_docs, 1000, 200)
# Print what the assignment asks for
print(f"Total documents loaded: {len(all_docs)}")
print(f"BC legislation pages: {len(bc_docs)}")
print(f"My strata bylaws pages: {len(strata_docs)}")
print(f"\nSample of first document content:")
print(all_docs[5].page_content[:500])
print(f"\nMetadata: {all_docs[0].metadata}")
print(f"Chunk size 1000:")
print(f"  Total chunks: {len(chunks_1000)}")

chunk_sizes = [len(c.page_content) for c in chunks_1000]
print(f"  Smallest chunk: {min(chunk_sizes)} characters")
print(f"  Largest chunk: {max(chunk_sizes)} characters")
print(f"  Average chunk: {sum(chunk_sizes)//len(chunk_sizes)} characters")

print(f"\nSample chunk:")
print(chunks_1000[10].page_content)
print(f"\nMetadata: {chunks_1000[10].metadata}")

chunks_500 = chunk_documents(all_docs, 500, 100)
chunks_2000 = chunk_documents(all_docs, 2000, 400)

print(f"\nChunk size 500:")
print(f"  Total chunks: {len(chunks_500)}")
sizes_500 = [len(c.page_content) for c in chunks_500]
print(f"  Smallest: {min(sizes_500)}, Largest: {max(sizes_500)}, Average: {sum(sizes_500)//len(sizes_500)}")

print(f"\nChunk size 2000:")
print(f"  Total chunks: {len(chunks_2000)}")
sizes_2000 = [len(c.page_content) for c in chunks_2000]
print(f"  Smallest: {min(sizes_2000)}, Largest: {max(sizes_2000)}, Average: {sum(sizes_2000)//len(sizes_2000)}")

if os.path.exists("chroma_db"):
    print("Loading existing ChromaDB...")
    vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    print(f"Loaded vectorstore with {vectorstore._collection.count()} chunks")
else:
    print("Creating new ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks_1000,
        embedding=embeddings,
        persist_directory="chroma_db"
    )
    print(f"Stored {len(chunks_1000)} chunks in ChromaDB")
test_queries = [
    "What is the bylaw for keeping pets?",
    "What is the bylaw for exterior repairs?",
    "What is the bylaw for littering on property?",
]

for query in test_queries:
    print(f"\n{'=' * 60}")
    print(f"QUERY: {query}")
    print(f"{'=' * 60}")

    results = vectorstore.similarity_search(query, k=3)

    for i, doc in enumerate(results):
        print(f"\n--- Chunk {i + 1} ---")
        print(f"Source: {doc.metadata.get('source_type', 'unknown')}")
        print(f"Page: {doc.metadata.get('page', 'unknown')}")
        print(f"Content: {doc.page_content[:300]}")
        print(f"...")

strata_chunks = [c for c in chunks_1000 if c.metadata.get("source_type") == "my_strata_bylaws"]
bc_chunks = [c for c in chunks_1000 if c.metadata.get("source_type") == "bc_legislation"]
print(f"Strata bylaw chunks: {len(strata_chunks)}")
print(f"BC legislation chunks: {len(bc_chunks)}")

# Test retrieval with more results to see if strata appears further down
results = vectorstore.similarity_search("What is the bylaw for keeping pets?", k=10)
for i, doc in enumerate(results):
    print(f"Result {i+1}: {doc.metadata.get('source_type')} - Page {doc.metadata.get('page')}")

llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant that answers questions about BC strata property bylaws.
Use ONLY the following context to answer the question. If the answer is not in the context, say "I cannot find this information in the provided bylaws."

Context:
{context}

Question: {question}

Answer:"""
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    chain_type_kwargs={"prompt": prompt_template},
    return_source_documents=True,
)

# Run same 3 queries
for query in test_queries:
    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}")
    result = qa_chain.invoke({"query": query})
    print(f"\nANSWER: {result['result']}")
    print(f"\nSources used:")
    for doc in result['source_documents']:
        print(f"  - {doc.metadata.get('source_type')} | Page {doc.metadata.get('page')}")


print("\n\n=== COMPARISON QUERIES ===\n")

comparison_query = "What are the rules about rentals?"

# Step 1: Get BC legislation answer
bc_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3, "filter": {"source_type": "bc_legislation"}}
)
bc_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=bc_retriever,
    chain_type_kwargs={"prompt": prompt_template},
)
bc_answer = bc_chain.invoke({"query": comparison_query})

# Step 2: Get my strata answer
strata_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3, "filter": {"source_type": "my_strata_bylaws"}}
)
strata_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=strata_retriever,
    chain_type_kwargs={"prompt": prompt_template},
)
strata_answer = strata_chain.invoke({"query": comparison_query})

print(f"BC LEGISLATION says:\n{bc_answer['result']}\n")
print(f"MY STRATA says:\n{strata_answer['result']}\n")

# Step 3: Ask LLM to compare
comparison_prompt = f"""Compare these two answers about rentals bylaws:

BC Legislation: {bc_answer['result']}

My Strata Bylaws: {strata_answer['result']}

What are the key differences?"""

comparison = llm.invoke(comparison_prompt)
print(f"COMPARISON:\n{comparison.content}")
print("\n\n=== STEP 6: EVALUATION ===\n")

eval_questions = [
    {
        "question": "Can I rent my unit on Airbnb?",
        "expected": "No, strata bylaws prohibit short-term rentals including Airbnb"
    },
    {
        "question": "Can I do repairs and changes in my house without informing council or strata manager?",
        "expected": "No, must inform or get approval from strata council"
    },
    {
        "question": "Is there any bylaw for exterior change to the common property specially exteriors of my strata unit?",
        "expected": "Yes, there should be specific rules with examples of what is restricted"
    },
    {
        "question": "Is there any bylaw for car parking spots?",
        "expected": "Yes, especially regarding visitor parking spots"
    },
    {
        "question": "What is the bylaw when selling my property?",
        "expected": "Must inform strata corporation when selling"
    },
]

retrieval_score = 0
faithfulness_score = 0
correctness_score = 0

for i, item in enumerate(eval_questions):
    print(f"\n{'=' * 60}")
    print(f"Q{i + 1}: {item['question']}")
    print(f"EXPECTED: {item['expected']}")
    print(f"{'=' * 60}")

    result = qa_chain.invoke({"query": item["question"]})
    print(f"\nACTUAL ANSWER: {result['result']}")
    print(f"\nSources:")
    for doc in result['source_documents']:
        print(f"  - {doc.metadata.get('source_type')} | Page {doc.metadata.get('page')}")

# After running, manually score each question and add:
# retrieval_score += 1  (if right chunks retrieved)
# faithfulness_score += 1  (if answer is grounded in context)
# correctness_score += 1  (if answer is actually correct)

print(f"\n\n=== FINAL SCORES ===")
print(f"Retrieval:    3.5/5")
print(f"Faithfulness: 5/5")
print(f"Correctness:  3/5")
