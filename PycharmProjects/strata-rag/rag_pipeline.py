import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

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
