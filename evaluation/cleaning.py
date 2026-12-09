from bs4 import BeautifulSoup
import re

def extract_corpus(soup):
    corpus = []

    for div in soup.find_all("DIV2"):
        head = div.find("HEAD")
        lines = div.find_all("L")

        if head and lines:

            cleaned_lines = [
                l.get_text(strip=True)
                for l in lines
                if is_real_line(l.get_text())
            ]

            corpus.append({
                "head": head.get_text(strip=True),
                "text": " ".join(cleaned_lines)
            })

    return corpus

def is_real_line(text):
    text = text.strip()

    # Skip lines consisting only of dots/spaces
    if all(c in ". " for c in text):
        return False

    return True

def is_valid_tale(head):
    h = head.upper()
    return (
        "GAMELYN" not in h and
        "APPENDIX" not in h and
        "SPURIOUS" not in h
    )

def clean_text(text):
    # Remove folio references
    text = re.sub(r'on leaf\d+(?:,\w+)?', '', text)

    # Remove bracketed editorial notes
    text = re.sub(r'\[.*?\]', '', text)

    # Remove section headers like "§ 1. ..."
    text = re.sub(r'§\s*\d+.*?\.', '', text)

    # Remove odd separators
    text = text.replace("//", " ")

    # Replace editorial line markers with spaces
    text = text.replace("/", " ")

    # Remove pilcrow symbols but preserve word boundaries
    text = text.replace("¶", " ")

    # Collapse multiple whitespace into a single space
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

def remove_editorial_notes(soup):
    for tag in soup.find_all(["NOTE1", "NOTE2"]):
        tag.decompose()

    return soup

def load_file(file):
    with open(file, "r", encoding="utf-8") as file:
        corpus = BeautifulSoup(file, "xml")
    return corpus

def create_valid_corpus(soup):
    corpus = extract_corpus(soup)
    valid_corpus = [
        item
        for item in corpus
        if is_valid_tale(item["head"])
    ]
    return valid_corpus

def clean_corpus(corpus):
    for item in corpus:
        item["text"] = clean_text(item["text"])
    return corpus

def pipeline_for_corpus(file):
    soup = load_file(file)
    soup_sans_edit = remove_editorial_notes(soup)
    valid_corpus = create_valid_corpus(soup_sans_edit)
    cleaned_corpus = clean_corpus(valid_corpus)
    return cleaned_corpus

    

    
    

    
    