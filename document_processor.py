# document_processor.py
import os
from typing import List
import pdfplumber

def extract_text_from_file(file_path: str) -> str:
    """
    Extracts raw text from .txt, .md, and .pdf files.
    Raises ValueError for unsupported formats or unreadable content.
    """
    _, extension = os.path.splitext(file_path.lower())
    extracted_text = ""

    if extension in [".txt", ".md"]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                extracted_text = f.read()
        except Exception as e:
            raise ValueError(f"Failed to read text file: {str(e)}")

    elif extension == ".pdf":
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        extracted_text += page_text + "\n"
        except Exception as e:
            raise ValueError(f"Failed to parse PDF document: {str(e)}")
    else:
        raise ValueError("Unsupported file format. Please upload .txt, .md, or .pdf")

    # Clean up excess whitespace while preserving structure
    extracted_text = extracted_text.strip()
    
    if not extracted_text:
        raise ValueError("The provided document contains no readable text.")

    return extracted_text

def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """
    Splits text into fixed-size chunks with a specified character overlap.
    """
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0.")
    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be less than chunk size.")

    chunks = []
    start = 0
    text_length = len(text)

    # If text is shorter than chunk size, return it as a single chunk
    if text_length <= chunk_size:
        return [text]

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        
        # Move the window forward by chunk_size minus overlap
        start += (chunk_size - chunk_overlap)

    return chunks