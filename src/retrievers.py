import os
from llama_index.core import ServiceContext, StorageContext, VectorStoreIndex, load_index_from_storage, Settings
from llama_index.core.indices.postprocessor import MetadataReplacementPostProcessor, SentenceTransformerRerank
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.node_parser import HierarchicalNodeParser, SentenceWindowNodeParser, get_leaf_nodes
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

def create_local_embedding(model_name="BAAI/bge-small-en-v1.5", cache_folder="./hf_cache", fallback_dim=384):
    try:
        return HuggingFaceEmbedding(model_name=model_name, cache_folder=cache_folder, show_progress_bar=False)
    except Exception as exc:
        print(f"⚠️ HuggingFace embedding başlatılamadı: {exc}. MockEmbedding kullanılacak.")
        return MockEmbedding(embed_dim=fallback_dim)

def build_reranker_or_none(model_name="BAAI/bge-reranker-base", top_n=2):
    try:
        return SentenceTransformerRerank(top_n=top_n, model=model_name)
    except Exception:
        return None

def build_sentence_window_pipeline(documents, llm, embed_model, save_dir="./sentence_index"):
    node_parser = SentenceWindowNodeParser.from_defaults(window_size=3, window_metadata_key="window", original_text_metadata_key="original_text")
    Settings.llm = llm
    Settings.embed_model = embed_model
    Settings.node_parser = node_parser

    if not os.path.exists(save_dir):
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=save_dir)
    else:
        index = load_index_from_storage(StorageContext.from_defaults(persist_dir=save_dir))

    postproc = MetadataReplacementPostProcessor(target_metadata_key="window")
    rerank = build_reranker_or_none(top_n=2)
    node_postprocessors = [postproc]
    if rerank: node_postprocessors.append(rerank)

    return index.as_query_engine(similarity_top_k=6, node_postprocessors=node_postprocessors)

def build_automerging_pipeline(documents, llm, embed_model, save_dir="./merging_index"):
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[2048, 512, 128])
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)

    Settings.llm = llm
    Settings.embed_model = embed_model

    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(nodes)

    if not os.path.exists(save_dir):
        index = VectorStoreIndex(leaf_nodes, storage_context=storage_context)
        index.storage_context.persist(persist_dir=save_dir)
    else:
        index = load_index_from_storage(StorageContext.from_defaults(persist_dir=save_dir))

    base_retriever = index.as_retriever(similarity_top_k=12)
    retriever = AutoMergingRetriever(base_retriever, index.storage_context, verbose=False)
    rerank = build_reranker_or_none(top_n=3)
    
    node_postprocessors = [rerank] if rerank else []
    return RetrieverQueryEngine.from_args(retriever, node_postprocessors=node_postprocessors)

def build_semantic_hybrid_pipeline(documents, llm, embed_model, save_dir="./semantic_hybrid_index"):
    Settings.llm = llm
    Settings.embed_model = embed_model
    
    if not os.path.exists(save_dir):
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=save_dir)
    else:
        index = load_index_from_storage(StorageContext.from_defaults(persist_dir=save_dir))
        
    return index.as_query_engine(similarity_top_k=6)
