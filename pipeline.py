import os
# Force CPU usage
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import re
from collections import Counter
import time
import torch
import fitz
from concurrent.futures import ThreadPoolExecutor, as_completed
from sentence_transformers import util
from helper import (
    infer_job, get_query_embedding, score_section, summarize, extract_page_context, get_models
)

# Ensure PyTorch uses CPU
torch.cuda.is_available = lambda: False
torch.device('cpu')

# --- Config ---
INPUT_DIR = "input"
OUTPUT_FILE = "output/job_insights.json"
TOP_K = 10

# Load persona
with open(os.path.join(INPUT_DIR, "persona.json")) as f:
    persona_data = json.load(f)

# Extract persona and job
persona = persona_data.get("persona", {})
job = persona_data.get("job_to_be_done", {}).get("task") if "job_to_be_done" in persona_data else None

# Get PDF filenames from documents list
pdf_filenames = [doc["filename"] for doc in persona_data.get("documents", []) if "filename" in doc]

# Load outlines
results = []
doc_titles = []
for filename in os.listdir(INPUT_DIR):
    if filename.endswith("_outline.json"):
        filepath = os.path.join(INPUT_DIR, filename)
        try:
            if os.path.getsize(filepath) == 0:
                print(f"Warning: Empty outline file skipped: {filename}")
                continue

            with open(filepath, 'r', encoding='utf-8') as f:
                doc_data = json.load(f)

            if not isinstance(doc_data, dict) or "title" not in doc_data or "outline" not in doc_data:
                print(f"Warning: Invalid outline format in {filename}")
                continue

            doc_title = doc_data["title"]
            doc_titles.append(doc_title)

            for section in doc_data["outline"]:
                if isinstance(section, dict) and "text" in section:
                    results.append({
                        "document": filename.replace("_outline.json", ".pdf"),
                        "section": section.get("text", ""),
                        "page": section.get("page", 1),
                        "level": section.get("level", 1),
                        "doc_title": doc_title
                    })
        except json.JSONDecodeError:
            print(f"Error: Could not parse JSON in {filename}")
        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")

# Infer job if missing
if not job:
    pdf_filenames = [f for f in os.listdir(INPUT_DIR) if f.endswith('.pdf')]
    job = infer_job(persona, doc_titles, pdf_filenames)

# Embed persona + job
query_embedding = get_query_embedding(persona, job)
def tokenize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def ensure_diversity(ranked, similarity_threshold=0.9, max_word_freq=1, top_k=10):
    if not ranked:
        return []
    
    embed_model, _ = get_models()
    word_counts = Counter()
    diverse_results = []

    for candidate in ranked:
        tokens = tokenize(candidate["section"])

        # Filter out by word repetition in context only (not using title anymore)
        if any(word_counts[tok] >= max_word_freq for tok in tokens):
            continue

        # Filter out semantically similar items
        is_similar = False
        candidate_embedding = embed_model.encode(candidate["section"], convert_to_tensor=True)

        for selected in diverse_results:
            selected_embedding = embed_model.encode(selected["section"], convert_to_tensor=True)
            similarity = util.cos_sim(candidate_embedding, selected_embedding).item()
            if similarity > similarity_threshold:
                is_similar = True
                break

        if not is_similar:
            diverse_results.append(candidate)
            for tok in tokens:
                word_counts[tok] += 1

        if len(diverse_results) >= top_k:
            break

    return diverse_results

# Score and rank in parallel
def process_section(section_data):
    section_data["score"] = score_section(
        section_data["section"], 
        query_embedding,
        persona=persona,
        job=job
    )
    return section_data

# Process sections in parallel
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(process_section, r) for r in results]
    results = [f.result() for f in as_completed(futures)]

# Filter out low-scoring results and sort
min_score = 0.20 # Adjust this threshold as needed
filtered_results = [r for r in results if r["score"] >= min_score]
initial_top_k = 40  # Expand candidate pool
ranked = sorted(filtered_results, key=lambda x: x["score"], reverse=True)[:initial_top_k]
ranked = ensure_diversity(ranked, similarity_threshold=0.9)[:TOP_K]

# Build output
output = {
    "metadata": {
        "input_documents": pdf_filenames,
        "persona": persona,
        "job_to_be_done": job,
        "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    },
    "extracted_sections": [],
    "subsection_analysis": []
}

def process_ranked_item(r, idx):
    pdf_path = os.path.join(INPUT_DIR, r["document"])
    page_number = r["page"]
    heading_text = r["section"]

    # Extract paragraph under heading
    raw_text = extract_page_context(pdf_path, page_number)
    
    # Only summarize if the text is long enough to be meaningful
    if raw_text and len(raw_text.split()) > 10:  # Only summarize if we have enough content
        refined_text = summarize(raw_text, persona=persona, job=job)
    else:
        refined_text = heading_text

    return {
        "extracted_section": {
            "document": r["document"],
            "section_title": heading_text,
            "importance_rank": idx + 1,
            "page_number": page_number
        },
        "subsection_analysis": {
            "document": r["document"],
            "refined_text": refined_text or heading_text,
            "page_number": page_number
        }
    }

# Process items sequentially to avoid model loading issues
for idx, r in enumerate(ranked):
    try:
        result = process_ranked_item(r, idx)
        output["extracted_sections"].append(result["extracted_section"])
        output["subsection_analysis"].append(result["subsection_analysis"])
    except Exception as e:
        print(f"Error processing item {idx}: {str(e)}")
        # Add placeholder for failed items
        output["extracted_sections"].append({
            "document": r.get("document", "unknown"),
            "section_title": r.get("section", ""),
            "importance_rank": idx + 1,
            "page_number": r.get("page", 1)
        })
        output["subsection_analysis"].append({
            "document": r.get("document", "unknown"),
            "refined_text": r.get("section", "[Content not available]"),
            "page_number": r.get("page", 1)
        })

# Save
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
with open(OUTPUT_FILE, "w") as f:
    json.dump(output, f, indent=2)

print(f"✅ Output saved to {OUTPUT_FILE}")
