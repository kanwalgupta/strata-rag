# Strata Bylaws Q&A System — RAG Pipeline

A retrieval-augmented generation (RAG) system that lets strata property owners ask plain English questions about BC strata legislation and their specific strata corporation bylaws. Built with LangChain, ChromaDB, and OpenAI.

## Data

Two real-world PDF documents (not included in repo for privacy):

- **BC Strata Property Act** — Full multi-section legislation from bclaws.gov.bc.ca (144 pages). The complete legal framework governing all strata corporations in British Columbia.
- **KAS284 Strata Corporation Bylaws** — My strata corporation's specific bylaws (33 pages). Contains corporation-specific rules on rentals, parking, insurance, alterations, and more.

Both are real legal documents with messy formatting — inconsistent spacing (e.g., "stratalotto" instead of "strata lot"), broken words across lines, and dense legal language. This is exactly the kind of data that breaks in interesting ways.

## Setup

```bash
uv init strata-rag
cd strata-rag
uv add langchain langchain-community langchain-openai langchain-chroma langchain-text-splitters chromadb python-dotenv pypdf
```

Create `.env` with your OpenAI API key:
```
OPENAI_API_KEY=your-key-here
```

Place your PDF documents in a `data/` folder.

## Pipeline Steps

### Step 1: Loading

Loaded both PDFs using `PyPDFLoader`, which splits each PDF by page. Added custom `source_type` metadata to every document for filtering later.

- **Total documents loaded:** 177 (144 BC legislation + 33 strata bylaws)
- PDF text quality was poor — words merged together due to how the PDFs were generated. This affected both retrieval quality and answer readability but the system still performed reasonably well.

### Step 2: Chunking

Used `RecursiveCharacterTextSplitter` with three different chunk sizes to compare performance:

| Chunk Size | Overlap | Total Chunks | Smallest | Largest | Average |
|-----------|---------|-------------|----------|---------|---------|
| 500       | 100     | 892         | 111      | 500     | 437     |
| 1000      | 200     | 446         | 206      | 1000    | 864     |
| 2000      | 400     | 283         | 374      | 2000    | 1359    |

Doubling the chunk size roughly halved the number of chunks. Larger chunk sizes produced fewer tiny fragments — the smallest chunk at size 2000 was 374 characters versus 111 at size 500, meaning the splitter had more room to make clean cuts at paragraph boundaries rather than mid-sentence.

Selected **chunk size 1000** for the main pipeline as a balanced middle option between precision and context preservation.

### Step 3: Embedding and Storage

Embedded 446 chunks using OpenAI's embedding model and stored them in ChromaDB with persistence to disk. The persistent storage means embeddings only need to be computed once — subsequent runs load the existing database.

### Step 4: Retrieval Testing

Tested 3 queries before wiring up the LLM:

**Query 1: "What is the bylaw for keeping pets?"**
- Chunk 1: ✅ Relevant — directly about limits to pet bylaws and guide dogs
- Chunk 2: ✅ Relevant — about animals being leashed on common property
- Chunk 3: ❌ Not relevant — table of contents listing bylaw amendment procedures

**Query 2: "What is the bylaw for exterior repairs?"**
- Chunk 1: ✅ Relevant — directly about strata corporation's duty to repair building exterior
- Chunk 2: ✅ Relevant — more detail on exterior repair responsibilities
- Chunk 3: ❌ Not relevant — about bylaw enforcement generally

**Query 3: "What is the bylaw for littering on property?"**
- Chunk 1: ❌ Not relevant — table of contents about bylaw enforcement
- Chunk 2: ❌ Partially relevant — about fines for bylaw contravention generally
- Chunk 3: ❌ Not relevant — about landlord giving bylaws to tenants

**Retrieval summary:** Pets 2/3 relevant, exterior repairs 2/3 relevant, littering 0/3 relevant.

#### Key Discovery: Volume Imbalance

All retrieved chunks came from BC legislation — none from my strata bylaws. Investigation revealed the cause:

- BC legislation chunks: **437**
- My strata bylaw chunks: **9**

The BC legislation dominates retrieval by sheer volume. When expanding to k=10 results, strata bylaw chunks appeared at positions 6 and 9 — they exist in the database but are consistently outranked.

**Solution: Metadata filtering.** By filtering retrieval by `source_type`, I can query each source separately and guarantee both are represented. This enabled the comparison feature described below.

### Step 5: RAG Chain

Built a `RetrievalQA` chain with a custom prompt template that instructs the LLM to only answer from the provided context and admit when information isn't available.

The basic chain worked well for single-source questions. But the real value came from building a **cross-document comparison feature**:

1. Query BC legislation separately (filtered by `source_type: bc_legislation`)
2. Query my strata bylaws separately (filtered by `source_type: my_strata_bylaws`)
3. Ask the LLM to compare the two answers and highlight differences

**Example — rental bylaws comparison:**

The system found that BC legislation prohibits strata corporations from screening tenants and requires landlords to provide bylaws to tenants. My strata bylaws go further — they explicitly ban all short-term rentals including Airbnb, VRBO, bed and breakfasts, and any booking platform. This is a genuinely useful finding that a strata owner would want to know.

### Step 6: Evaluation

Ran 5 questions where I knew the expected answer:

| # | Question | Retrieval | Faithfulness | Correctness |
|---|----------|-----------|-------------|-------------|
| 1 | Can I rent my unit on Airbnb? | ✅ | ✅ | ✅ |
| 2 | Can I do repairs without informing council? | ❌ | ✅ | ❌ |
| 3 | Any bylaw for exterior changes to strata unit? | ✅ | ✅ | ✅ |
| 4 | Any bylaw for car parking spots? | ✅ | ✅ | ½ |
| 5 | What is the bylaw when selling my property? | ½ | ✅ | ½ |

**Final Scores:**
- Retrieval: **3.5/5**
- Faithfulness: **5/5**
- Correctness: **3/5**

**Faithfulness was perfect** — the system never hallucinated. When it couldn't find information, it honestly said so (Q2) rather than making something up. This is because the prompt template explicitly instructs the LLM to admit when information is not in the context.

**Q2 failed** because the relevant strata bylaw chunks about repairs weren't retrieved — the same volume imbalance problem from Step 4. The system retrieved BC legislation about repairs instead of my strata's specific rules. Metadata filtering would fix this.

**Q4 and Q5 were partially correct** — the system found relevant bylaws but missed specific details (visitor parking for Q4, notification requirement for Q5).

## Stretch Goals Completed

- **A) Chunk comparison:** Tested 3 chunk sizes (500, 1000, 2000) with stats showing tradeoffs between precision and context.
- **C) Metadata filtering:** Added `source_type` metadata to all chunks, implemented filtered retrieval to solve the volume imbalance problem, and built a cross-document comparison feature.
- **E) Multi-document:** Loaded 2 different PDFs (government legislation + private strata bylaws) into the same vector store with source tagging.

## What Worked

- The custom prompt template prevented hallucination entirely (5/5 faithfulness)
- Metadata filtering solved the volume imbalance between documents
- Cross-document comparison provided genuinely useful analysis (BC default vs my strata's rules)
- The system correctly identified that my strata bans Airbnb while BC legislation doesn't address short-term rentals

## What Didn't Work

- PDF text extraction quality was poor — merged words affected both embedding quality and answer readability
- Volume imbalance (437 vs 9 chunks) made the smaller document nearly invisible in unfiltered retrieval
- The littering query returned no relevant results — likely because neither document has a specific littering bylaw

## What I'd Improve With More Time

- Use a better PDF extraction tool (or OCR) to fix the spacing issues before chunking
- Implement hybrid search (BM25 + vector) to catch keyword matches that semantic search misses
- Add a Streamlit UI for interactive querying
- Test with more strata documents (meeting minutes, financial reports) to build a comprehensive strata knowledge base
- Implement automatic source-balanced retrieval that always pulls from both documents without needing explicit metadata filters

## Tech Stack

- **LangChain** — document loading, text splitting, chain orchestration
- **ChromaDB** — vector storage and similarity search
- **OpenAI** — embeddings (text-embedding-ada-002) and LLM (GPT-4o-mini)
- **PyPDF** — PDF text extraction
- **Python / uv** — runtime and package management
