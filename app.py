import os
import warnings
import nest_asyncio
from glob import glob
from tqdm.auto import tqdm

from llama_index.llms.ollama import Ollama
from llama_index.core.llms import MockLLM
from trulens_eval import Tru

from src.ingestion import load_custom_documents
from src.retrievers import (
    create_local_embedding, 
    build_sentence_window_pipeline, 
    build_automerging_pipeline, 
    build_semantic_hybrid_pipeline
)
from src.evaluation import setup_trulens_evaluator

warnings.filterwarnings('ignore')
nest_asyncio.apply()

def main():
    print("🚀 İleri Seviye Yerel RAG Pipeline Başlatılıyor...\n")

    search_dir = os.path.join(os.getcwd(), "data", "sample_documents")
    extensions = ["*.pdf", "*.xlsx", "*.xls", "*.txt", "*.csv"]
    test_files = []
    
    for ext in extensions:
        test_files.extend(glob(os.path.join(search_dir, ext)))
        
    if not test_files:
        print(f"❌ '{search_dir}' dizininde belge bulunamadı. Lütfen doküman ekleyip tekrar deneyin.")
        return

    print(f"📥 {len(test_files)} dosya işleniyor...")
    docs = load_custom_documents(test_files)
    
    print("\n🧠 Modeller yükleniyor...")
    try:
        local_llm = Ollama(model="llama3:8b-instruct-q4_K_M", request_timeout=120.0, temperature=0.0)
        _ = local_llm.metadata
        print("✅ Ollama LLM hazır.")
    except Exception:
        print("⚠️ Ollama bulunamadı, MockLLM kullanılıyor.")
        local_llm = MockLLM(max_tokens=256)

    local_embed = create_local_embedding()

    print("\n🏗️ RAG Motorları inşa ediliyor...")
    semantic_hybrid_engine = build_semantic_hybrid_pipeline(docs, local_llm, local_embed)
    print("✅ Motorlar hazır.")

    print("\n" + "="*60)
    print("🤖 RAG CLI PANELİ (Çıkmak için 'q' yazın)")
    print("="*60)

    while True:
        question = input("\nSoru: ").strip()
        if question.lower() in ['q', 'exit', 'çıkış']:
            print("👋 Sistemden çıkılıyor...")
            break
        if not question:
            continue
            
        print("⏳ Yanıt üretiliyor...")
        try:
            response = semantic_hybrid_engine.query(question)
            print("\nCevap:\n", str(response))
            
            if hasattr(response, 'source_nodes') and response.source_nodes:
                print("\n📚 Kaynaklar:")
                for i, node in enumerate(response.source_nodes[:2]):
                    print(f"[{i+1}] {node.node.get_content()[:150]}...")
        except Exception as e:
            print(f"❌ Hata: {e}")

if __name__ == "__main__":
    main()
