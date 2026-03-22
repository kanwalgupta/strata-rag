import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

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

# Print what the assignment asks for
print(f"Total documents loaded: {len(all_docs)}")
print(f"BC legislation pages: {len(bc_docs)}")
print(f"My strata bylaws pages: {len(strata_docs)}")
print(f"\nSample of first document content:")
print(all_docs[5].page_content[:500])
print(f"\nMetadata: {all_docs[0].metadata}")
