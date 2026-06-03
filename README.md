# Advanced Local RAG Pipeline 🚀

An advanced Retrieval-Augmented Generation (RAG) pipeline built entirely around local models and self-hosted components. The project combines modern retrieval strategies with locally running Large Language Models (LLMs) to deliver accurate, context-aware responses while keeping all processing on your own infrastructure.

## Features

* **Fully Local Architecture** – Run the entire pipeline locally using Ollama and Hugging Face models without relying on external AI services.
* **Local LLM Integration** – Compatible with Ollama-powered models such as Llama 3 and other supported open-source LLMs.
* **Advanced Retrieval Techniques**

  * Sentence Window Retrieval
  * Auto-Merging Retrieval
  * Semantic Hybrid Retrieval
  * HyDE (Hypothetical Document Embeddings)
  * Multi-Query Retrieval
  * BM25 Ranking
* **Evaluation & Monitoring**

  * Measure Answer Relevance
  * Evaluate Context Relevance
  * Assess Groundedness
  * Powered by TruLens for comprehensive RAG performance analysis.
* **Multi-Format Document Support** – Process and retrieve information from PDF, CSV, TXT, and Excel files.

## Installation

1. Install the required dependencies:

```bash
pip install -r requirements.txt
```

2. Place your documents inside the `data/sample_documents/` directory.

Supported formats include:

* PDF
* TXT
* CSV
* XLSX

3. Make sure Ollama is installed and running on your machine. For example:

```bash
ollama run llama3:8b-instruct-q4_K_M
```

## Usage

Start the application and launch the terminal-based question-answering assistant:

```bash
python app.py
```

Once the pipeline is initialized, you can interact with your local knowledge base through natural language queries and receive context-aware responses generated from the indexed documents.

## Tech Stack

* Ollama
* LlamaIndex
* Hugging Face Embeddings
* BM25 Retriever
* TruLens
* Python

## Project Goal

The primary objective of this project is to demonstrate how modern RAG systems can be implemented entirely on local infrastructure while leveraging advanced retrieval strategies and evaluation frameworks. It serves as a practical reference for developers interested in building privacy-focused, production-ready RAG applications.
