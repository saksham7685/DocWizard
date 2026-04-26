import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import fitz
import json
import re
import time
from collections import defaultdict

def classify_by_font_size(span, font_ranks, title_texts):
    size = round(span["size"], 1)
    rank = font_ranks.get(size)
    if rank is None:
        return None

    text = span["text"]
    if text in title_texts:
        return None  # prevent reusing title as heading

    if rank == 0:
        return "H1"
    elif rank == 1:
        return "H2"
    elif rank == 2:
        return "H3"
    elif rank == 3:
        return "H4"  # will be removed from output
    return None

def is_likely_heading(text, size_rank, y, page_height):
    # Skip very small font ranks
    if size_rank > 3:
        return False

    # Too long — likely a paragraph
    if len(text.split()) > 15:
        return False

    # Ends in punctuation — unless it's a structured number
    if re.search(r"[.!?]$", text) and not re.match(r"^\d+(\.\d+)*", text):
        return False

    # Skip lines too low on page (e.g., footer or signature)
    if y > page_height * 0.9:
        return False

    # Avoid lines with lowercase first word in multi-word lines
    words = text.split()
    if len(words) > 1 and words[0][0].islower():
        return False

    return True

def is_paragraph_line(text, size, font_ranks, seen, y, page_height ,page):
    # Too long
    if len(text.split()) > 15:
        return True

    # Ends in punctuation (but not numeric heading)
    if re.search(r"[.!?]$", text) and not re.match(r"^\d+(\.\d+)*", text):
        return True

    # Starts lowercase
    words = text.split()
    if len(words) > 1 and words[0][0].islower():
        return True

    # Font rank too low (i.e., smaller font)
    if font_ranks.get(size, 99) > 3:
        return True

    # Line repeats
    if text.lower() in seen:
        return True

    # Footer or bottom of page
    if y > page_height * 0.9:
        return True 

    if page == 0 and size == max(font_ranks.keys()):
        if len(text.split()) <= 5 and text.lower() in seen:
            return True 

    return False

def is_paragraph_block(lines):
    """
    Heuristic to detect paragraph-like blocks:
    - More than 2 lines
    - Lines are close together vertically
    - Lines have similar font sizes
    """
    if len(lines) < 2:
        return False

    # Check vertical spacing between lines and font size consistency
    prev_y = None
    prev_size = None
    consistent = True
    for line in lines:
        spans = line.get("spans", [])
        if not spans:
            continue
        y = spans[0]["bbox"][1]
        size = spans[0].get("size", 0)

        if prev_y is not None:
            if abs(y - prev_y) > 20:  # Too much vertical jump
                consistent = False
                break
        if prev_size is not None and abs(size - prev_size) > 1:
            consistent = False
            break

        prev_y = y
        prev_size = size

    return consistent

def extract_outline(pdf_path, max_pages=50):
    start_total = time.time()
    doc = fitz.open(pdf_path)
    text_spans = []
    seen = set()
    title_lines = []

    all_sizes = set()
    font_usage = defaultdict(int)

    for i, page in enumerate(doc[:max_pages]):
        page_height = page.rect.height
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            lines = block.get("lines", [])
            if is_paragraph_block(lines):
                continue
            for line in lines:
                spans = line.get("spans", [])
                
                # 🚫 Skip lines that look like tables
                if len(spans) >= 3:
                    avg_span_width = sum(s["bbox"][2] - s["bbox"][0] for s in spans) / len(spans)
                    line_width = spans[-1]["bbox"][2] - spans[0]["bbox"][0]
                    density = line_width / avg_span_width if avg_span_width else 0

                    short_count = sum(1 for s in spans if len(s["text"].strip()) < 10)
                    if density > 1.0 or short_count / len(spans) > 0.2:
                        continue  # skip likely table row

                for span in spans:
                    text = span["text"].strip()
                    if not text or len(text) < 2:
                        continue
                    if span["bbox"][3] > page_height * 0.9:
                        continue
                    if text.isdigit() and len(text) < 3:
                        continue

                    font_size = round(span.get("size", 0), 1)
                    all_sizes.add(font_size)
                    font_usage[font_size] += 1

                    text_spans.append({
                        "text": text,
                        "page": i,
                        "y": span["bbox"][1],
                        "size": font_size
                    })

    print(f"✉️ Candidate spans: {len(text_spans)}")

    sorted_sizes = sorted(all_sizes, reverse=True)
    font_ranks = {size: rank for rank, size in enumerate(sorted_sizes)}
    print("📏 Font size ranks:", font_ranks)

    # Title is the largest text on page 1
    for span in text_spans:
        if span["page"] == 0 and font_ranks.get(span["size"], 99) == 0:
            if len(span["text"].split()) < 10:  # Heuristic: title is short
                title_lines.append(span["text"])

    title_texts = set(title_lines)

    outline = []
    first_h1_text = None

    for span in text_spans:
        text = span["text"]
        page = span["page"]
        y = span["y"]
        size = span["size"]

        # 🧠 NEW: Filter out paragraph-like lines
        if is_paragraph_line(text, size, font_ranks, seen, y, doc[page].rect.height ,page):
            continue
        if not is_likely_heading(text, font_ranks.get(span["size"], 99), span["y"], page_height):
            continue


        if text.lower() in seen or re.match(r"^\d+\.?$", text):
            continue
        seen.add(text.lower())

        level = classify_by_font_size(span, font_ranks, title_texts)

        # Promote numeric structured headings (like 1.2 or 3.4.5)
        if re.match(r"^\d+(\.\d+)*", text) and level in {"H2", "H3"}:
            level = "H1" if text.count(".") == 0 else "H2"

        if not level:
            continue

        if len(text.split()) > 10:
            continue
        if re.fullmatch(r"[.\\\-_=•\s]{5,}", text):
            continue
        if re.search(r"[.!?]$", text) and level != "H3":
            continue

        # Capture the first H1 heading as the main title (if not already in title_lines)
        if level == "H1" and not first_h1_text:
            first_h1_text = text
            continue  # Skip adding this to the outline

        # Demote levels
        if level == "H2":
            new_level = "H1"
        elif level == "H3":
            new_level = "H2"
        elif level == "H4":
            new_level = "H3"
        else:
            new_level = level

        if new_level not in {"H1", "H2", "H3"}:
            continue

        outline.append({
            "level": new_level,
            "text": text,
            "page": page
        })

    h1_by_page = defaultdict(list)
    for item in outline:
        if item["level"] == "H1":
            h1_by_page[item["page"]].append(item)

    filtered_outline = []
    for page, items in h1_by_page.items():
        if len(items) > 8:
            # Sort H1s vertically
            items.sort(key=lambda x: x.get("y", 0))
            for item in items:
                text = item["text"]
                y = item.get("y", 0)
            keep = False

            # Keep if it looks like a real heading
            if (
                re.match(r"^\d+(\.\d+)*", text) or  # Numbered
                len(text.split()) >= 4 or           # Has enough words
                text.isupper()                      # All uppercase
            ):
                keep = True

            # Optional: check spacing from previous H1
            idx = items.index(item)
            if idx > 0:
                prev_y = items[idx - 1].get("y", 0)
                if abs(y - prev_y) < 40 and not keep:
                    continue  # Skip: likely label in form

            if keep:
                filtered_outline.append(item)
        else:
            filtered_outline.extend(items)

    # Include other (non-H1) levels directly
    for item in outline:
        if item["level"] != "H1":
            filtered_outline.append(item)

    # Sort final outline by page and vertical position
    filtered_outline.sort(key=lambda x: (x["page"], x.get("y", 0)))

    title = " ".join(title_lines).strip() or first_h1_text or "Untitled Document"
    
    return {
        "title": title,
        "outline": filtered_outline
    }

if __name__ == "__main__":
    overall_start = time.time()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", help="Path to PDF file")
    parser.add_argument("-o", "--output", default="outline.json", help="Output JSON file")
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        print("❌ PDF not found.")
        exit(1)

    result = extract_outline(args.pdf)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"✅ Outline saved to {args.output}")
    print(f"✅ TOTAL RUNTIME: {time.time() - overall_start:.2f} sec")