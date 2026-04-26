import os
import re
import torch
import fitz  # PyMuPDF
import numpy as np
from collections import Counter
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from sentence_transformers import SentenceTransformer, util
from functools import lru_cache

# Global configs with optimized models
EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
MODEL_NAME = "google/flan-t5-base"
DEVICE = -1  # CPU
CACHE_DIR = "./model_cache"

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_CACHE"] = os.path.expanduser("~/.cache/huggingface")
os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")
torch.set_num_threads(4)  # Limit CPU threads

@lru_cache(maxsize=1)
def get_models():
    """Load and cache both models with CPU optimizations"""
    try:
        cache_path = "./model_cache"
        embed_model = SentenceTransformer(
            EMBED_MODEL_NAME,
            device='cpu',
            cache_folder=cache_path
        )

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=cache_path, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME,
            local_files_only=True,
            cache_dir=cache_path,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float32
        ).to('cpu')

        summarizer = pipeline(
            "summarization",
            model=model,
            tokenizer=tokenizer,
            device=DEVICE,
            framework="pt"
        )

        return embed_model, summarizer

    except Exception as e:
        print(f"Error loading models: {str(e)}")
        raise

def summarize(text, persona, job, max_output_tokens=150):
    """Generate a concise summary focused on persona and job relevance"""
    try:
        _, summarizer = get_models()

        if isinstance(persona, dict):
            persona_str = ", ".join(f"{k}: {v}" for k, v in persona.items() if v)
        else:
            persona_str = str(persona)

        prompt = (
            f"Persona: {persona_str}\n"
            f"Task: {job}\n\n"
            "Extract and summarize only the most relevant information from the following text "
            "that directly helps achieve this goal. Focus on practical details, specific recommendations, "
            "and actionable insights. If the text contains lists, include the most relevant 4-5 items.\n\n"
            f"Text to summarize:\n{text[:2000]}"
        )

        summary = summarizer(
            prompt,
            max_length=max_output_tokens,
            min_length=40,
            do_sample=False,
            num_beams=3,
            temperature=0.7,
            length_penalty=1.5,
            no_repeat_ngram_size=3,
            batch_size=4  # Added batch size for performance
        )

        result = summary[0]["summary_text"].strip()

        if result:
            sentences = [s.strip() for s in result.split('.') if s.strip()]
            unique_sentences = []
            seen = set()
            for s in sentences:
                words = s.lower().split()
                key = ' '.join(sorted(set(words)))
                if key not in seen:
                    seen.add(key)
                    unique_sentences.append(s)

            result = '. '.join(unique_sentences[:4])
            if not result.endswith('.'):
                result += '.'

        return result or "[No relevant information found]"

    except Exception as e:
        print(f"Error in summarization: {str(e)}")
        return text[:200] + "..." if len(text) > 200 else text

def get_query_embedding(persona, job):
    """Generate a robust query embedding with persona and job context"""
    try:
        embed_model, _ = get_models()

        if isinstance(persona, dict):
            persona_str = ", ".join(f"{k}: {v}" for k, v in persona.items() if v)
        else:
            persona_str = str(persona)

        query_text = (
            f"Context: {persona_str}\n"
            f"Task: {job}\n\n"
            "Find the most relevant information that matches the given context and task requirements. "
            "Focus on key details, specific recommendations, and actionable insights."
        )

        with torch.no_grad():
            return embed_model.encode(
                query_text,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )

    except Exception as e:
        print(f"Error in get_query_embedding: {str(e)}")
        return torch.zeros(768)

def score_section(section_text, query_embedding, persona=None, job=None):
    """Enhanced scoring with semantic matching and term relevance"""
    try:
        embed_model, _ = get_models()

        section_embedding = embed_model.encode(
            section_text,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        base_score = util.cos_sim(
            query_embedding.unsqueeze(0),
            section_embedding.unsqueeze(0)
        ).item()

        word_count = len(section_text.split())
        if word_count > 0 and word_count < 20:
            base_score *= 0.7

        if persona and job:
            def get_term_score(terms, text, base_boost=0.1):
                score = 0.0
                text_lower = text.lower()
                for term in terms:
                    if not term or len(term) < 3:
                        continue
                    term = term.lower()
                    if term in text_lower:
                        term_boost = base_boost * (1 + len(term.split()) * 0.2)
                        score += term_boost * min(3, text_lower.count(term) * 0.5)
                return score

            persona_terms = [str(v) for v in persona.values() if v] if isinstance(persona, dict) else [str(persona)]
            job_terms = [term for term in str(job).split() if len(term) > 2]

            section_lower = section_text.lower()
            persona_boost = get_term_score(persona_terms, section_lower, 0.15)
            job_boost = get_term_score(job_terms, section_lower, 0.2)

            base_score += min(0.3, persona_boost)
            base_score += min(0.4, job_boost)

            if persona_boost > 0 and job_boost > 0:
                base_score += 0.25

        return max(0.0, min(1.0, base_score))

    except Exception as e:
        print(f"Error in score_section: {str(e)}")
        return 0.0

def extract_page_context(pdf_path, page_num, heading_y=None):
    """Extract text from PDF page with optional heading-based filtering"""
    try:
        doc = fitz.open(pdf_path)
        page = doc[page_num - 1]
        text = page.get_text()
        return text
    except Exception as e:
        print(f"Error extracting text from {pdf_path} page {page_num}: {str(e)}")
        return ""

def clean_text(text):
    """Clean and normalize text"""
    if not text:
        return ""
    return re.sub(r'\s+', ' ', text).strip()

def infer_job(persona, doc_titles=None, pdf_filenames=None):
    """Infer a job/task based on the provided persona and document context."""
    try:
        if isinstance(persona, dict):
            role = persona.get('role', '').lower()
            interests = persona.get('interests', '')
            description = persona.get('description', '')

            context_terms = []
            if doc_titles:
                context_terms.extend(doc_titles)
            if pdf_filenames:
                context_terms.extend(pdf_filenames)

            context = " ".join(str(term) for term in context_terms).lower()

            if any(term in role for term in ['student', 'learn', 'study']):
                return "Find educational resources and learning materials"
            elif any(term in role for term in ['researcher', 'scientist']):
                return "Gather research materials and academic papers"
            elif any(term in role for term in ['travel', 'tourist', 'explorer']):
                return "Plan a trip and find points of interest"
            elif any(term in context for term in ['resume', 'cv', 'job']):
                return "Find job search resources and career advice"
            elif any(term in context for term in ['health', 'medical', 'fitness']):
                return "Find health and wellness information"

        return "Find relevant information and resources"

    except Exception as e:
        print(f"Error inferring job: {str(e)}")
        return "Find relevant information"
