# Document Intelligence Pipeline

AI-powered document analysis that extracts structure, ranks, and summarizes relevant PDF sections based on user personas and tasks.

## Overview

Two-component system:
1. **PDF Outline Extraction** (`outline_script.py`) - Extracts hierarchical structure using font analysis
2. **Document Analysis** (`pipeline.py`) - Uses semantic search and LLM summarization to find relevant content

## Features

- Font-based heading detection (H1, H2, H3)
- Persona-based content extraction
- Semantic relevance scoring with embeddings
- AI-powered summarization (FLAN-T5)
- Diversity filtering for varied results
- CPU-optimized, no GPU required

## Installation

```bash
pip install torch transformers sentence-transformers PyMuPDF
```

Models download automatically on first run.

## Usage

**Step 1: Extract PDF outlines**
```bash
python outline_script.py input/document.pdf -o input/document_outline.json
```

**Outline output format:**
```json
{
  "title": "Document Title",
  "outline": [
    {"level": "H1", "text": "Main Section", "page": 1},
    {"level": "H2", "text": "Subsection", "page": 2}
  ]
}
```

**Batch process multiple PDFs:**
```bash
for file in input/*.pdf; do
  python outline_script.py "$file" -o "${file%.pdf}_outline.json"
done
```

**Step 2: Create `input/persona.json`**
```json
{
  "persona": {"role": "Travel Planner"},
  "job_to_be_done": {"task": "Plan a trip for 10 friends"},
  "documents": [{"filename": "document.pdf"}]
}
```

**Input directory structure:**
```
input/
├── persona.json
├── document.pdf
├── document_outline.json
└── document2_outline.json
```

**Step 3: Run analysis**
```bash
python pipeline.py
```

Output saved to `output/job_insights.json` with ranked sections and AI summaries.

**Output format:**
```json
{
  "metadata": {
    "input_documents": ["doc1.pdf"],
    "persona": {"role": "..."},
    "job_to_be_done": "...",
    "processing_timestamp": "2025-07-27 23:50:03"
  },
  "extracted_sections": [
    {
      "document": "doc1.pdf",
      "section_title": "Section Heading",
      "importance_rank": 1,
      "page_number": 1
    }
  ],
  "subsection_analysis": [
    {
      "document": "doc1.pdf",
      "refined_text": "AI-generated summary...",
      "page_number": 1
    }
  ]
}
```

## Configuration

**Outline extraction** (`outline_script.py`): `max_pages = 50`, auto font ranking, H1-H3 levels

**Analysis pipeline** (`pipeline.py`): `TOP_K = 10`, `min_score = 0.20`, `initial_top_k = 40`

**Models** (`helper.py`): sentence-transformers/all-mpnet-base-v2, google/flan-t5-base, CPU mode

## How It Works

**Outline extraction**: Analyzes font sizes, classifies headings (H1-H3), filters tables/paragraphs, outputs JSON structure

**Analysis pipeline**: Loads models, parses persona/outlines, scores sections by semantic relevance, diversifies results, summarizes content, saves to JSON

## Troubleshooting

- **No headings**: Adjust font thresholds in `classify_by_font_size()`
- **Models not downloading**: Check internet connection
- **Out of memory**: Reduce `max_workers` or process fewer documents
- **Empty results**: Lower `min_score` threshold

## License

Uses [sentence-transformers](https://www.sbert.net/) and [FLAN-T5](https://huggingface.co/google/flan-t5-base) (Apache 2.0)
