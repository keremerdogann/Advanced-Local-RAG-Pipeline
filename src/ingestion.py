import os
import pandas as pd
from pypdf import PdfReader
from llama_index.core import Document

def load_custom_documents(file_paths):
    """PDF, Excel, TXT, CSV dosyalarını okuyarak LlamaIndex Document nesnelerine dönüştürür."""
    print("📂 Dosyalar okunuyor ve ham metne dönüştürülüyor...")
    combined_documents = []

    for path in file_paths:
        if not os.path.exists(path):
            continue

        text = ""
        if path.endswith('.pdf'):
            reader = PdfReader(path)
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        elif path.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(path)
            text = "\n".join(df.apply(lambda row: " | ".join([str(v) for v in row.tolist()]), axis=1).tolist())
        elif path.endswith('.txt'):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif path.endswith('.csv'):
            df = pd.read_csv(path)
            text = "\n".join(df.apply(lambda row: " | ".join([str(v) for v in row.tolist()]), axis=1).tolist())

        if text.strip():
            doc = Document(text=text, metadata={"file_name": os.path.basename(path)})
            combined_documents.append(doc)

    unified_text = "\n\n".join([doc.text for doc in combined_documents])
    return [Document(text=unified_text)] if unified_text else []
