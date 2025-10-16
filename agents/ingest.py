# ingest.py
import os
import shutil
import asyncio
import nest_asyncio
from google import genai
from google.genai import types
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import setup_logger
from config import GEMINI_API_KEY, LLM_MODEL, EMBEDDING_MODEL, WORKING_DIR, EMBEDDING_DIM, MAX_TOKEN_SIZE

# Apply nest_asyncio to allow running asyncio in environments like Jupyter/Colab
nest_asyncio.apply()

# Create the Gemini client (new SDK uses Client instead of configure)
client = genai.Client(api_key=GEMINI_API_KEY)

# Setup logger
setup_logger("lightrag", level="INFO")


# --- Define Core Functions ---
async def llm_model_func(prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs):
    """Custom LLM function for Gemini using the new SDK."""
    try:
        # Combine system prompt and user prompt if needed
        messages = []
        if system_prompt:
            messages.append(types.Content(
                role="user",
                parts=[types.Part(text=system_prompt)]
            ))
        
        messages.append(types.Content(
            role="user",
            parts=[types.Part(text=prompt)]
        ))
        
        # Generate content using the new SDK
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=messages
        )
        return response.text
    except Exception as e:
        print(f"An error occurred during LLM generation: {e}")
        return ""


async def embedding_func(texts: list[str]):
    """A wrapper for the Gemini embedding function using the new SDK."""
    try:
        # The new SDK uses client.models.embed_content
        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM)
        )
        
        # Extract embeddings from the response
        if hasattr(result, 'embeddings'):
            return [emb.values for emb in result.embeddings]
        else:
            return result['embeddings']
    except Exception as e:
        print(f"An error occurred during embedding: {e}")
        return [[] for _ in texts]  # Return empty embeddings on error


# --- Main Ingestion Logic ---
async def main_ingest(source_file: str, knowledge_dir: str):
    """
    Initializes LightRAG and ingests data to create a permanent knowledge base.
    """
    if os.path.exists(knowledge_dir):
        print(f"Found existing knowledge base at '{knowledge_dir}'. Removing it to start fresh.")
        shutil.rmtree(knowledge_dir)
    os.makedirs(knowledge_dir, exist_ok=True)
    print(f"Created new directory for knowledge base at '{knowledge_dir}'.")

    # Initialize LightRAG for ingestion
    rag = LightRAG(
        working_dir=knowledge_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            max_token_size=MAX_TOKEN_SIZE,
            func=embedding_func,
        ),
    )
    
    # Initialize storage backends and pipeline
    await rag.initialize_storages()
    await initialize_pipeline_status()
    
    print(f"Starting ingestion for {source_file}...")
    if not os.path.exists(source_file):
        print(f"Error: File not found at {source_file}")
        return

    with open(source_file, "r", encoding="utf-8") as file:
        text = file.read()
    
    # Configure chunking parameters
    CHUNK_SIZE = 2000  # Characters per chunk (adjust based on your needs)
    DELAY_SECONDS = 5  # Delay between chunks in seconds
    
    # Split text into chunks
    chunks = [text[i:i+CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE)]
    total_chunks = len(chunks)
    
    print(f"Text split into {total_chunks} chunks. Processing with {DELAY_SECONDS}s delay between chunks...")
    
    # Insert chunks with delays
    for idx, chunk in enumerate(chunks, 1):
        print(f"Processing chunk {idx}/{total_chunks}...")
        try:
            await rag.ainsert(chunk)
            print(f"✓ Chunk {idx}/{total_chunks} completed")
            
            # Add delay between chunks (except after the last one)
            if idx < total_chunks:
                print(f"Waiting {DELAY_SECONDS}s before next chunk...")
                await asyncio.sleep(DELAY_SECONDS)
                
        except Exception as e:
            print(f"✗ Error processing chunk {idx}: {e}")
            # Longer delay on error before continuing
            if idx < total_chunks:
                await asyncio.sleep(DELAY_SECONDS * 2)
    
    print("Ingestion complete. Knowledge base created.")
    
    # Finalize storages
    await rag.finalize_storages()


if __name__ == "__main__":
    print("--- Starting Knowledge Base Ingestion ---")
    source_document = "story.txt"
    # Run the ingestion process
    asyncio.run(main_ingest(source_file=source_document, knowledge_dir=WORKING_DIR))
    print("--- Knowledge Base Ingestion Finished ---")
