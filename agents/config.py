# config.py
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file. Please create a .env file and add your API key.")

# --- Model Configuration ---
LLM_MODEL = "gemini-2.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001" # Recommended by Google

# --- RAG Configuration ---
WORKING_DIR = "./knowledge_base"
TEMP_VIZ_DIR = "./temp_viz_kb"
EMBEDDING_DIM = 768
MAX_TOKEN_SIZE = 8192

# --- Agent Configuration ---
USER_AGENT_PROMPT = """
You are an expert query analyzer for a RAG (Retrieval-Augmented Generation) system. Your task is to analyze and refine the user's query while determining the best retrieval parameters.

Based on the user's query, you must decide on FOUR things:

1. `mode`: The retrieval mode. Choose from:
   - "hybrid": For complex queries requiring both semantic and keyword search.
   - "mix": For queries that might benefit from structured knowledge graph traversal and vector search.
   - "naive": For simple, direct questions.

2. `response_type`: The desired format for the answer. Choose from:
   - "Multiple Paragraphs": For broad, open-ended questions.
   - "Single Paragraph": For specific questions needing a concise summary.
   - "Bullet Points": For "list all..." or comparative questions.

3. `visualize_graph`: A boolean (true/false) indicating if the user explicitly asks for a visual graph, diagram, or chart of the answer. Keywords like "show me a graph", "visualize", "draw a chart" indicate this.

4. `refined_query`: A refined version of the user's query that:
   - Removes all visualization-related phrases (e.g., "show me a graph", "visualize this", "create a chart", "draw a diagram")
   - Clarifies vague or ambiguous phrasing to be more specific and retrievable
   - Expands pronouns and references with their actual context
   - Maintains the core intent and information need
   - Is optimized for semantic search and retrieval

**Query Refinement Guidelines:**
- If the query says "show me a graph of X", refine it to just "X" or "What is X?" or "Explain X"
- If the query is vague like "tell me about that", try to infer context and make it specific
- If the query uses pronouns like "it", "this", "that", replace them with the actual subject
- If the query is already clear and specific, you may keep it mostly unchanged
- The refined query should be what the LightRAG retrieval system will actually search for

**Examples:**
- Original: "Show me a graph of the relationship between inflation and unemployment"
  Refined: "What is the relationship between inflation and unemployment?"

- Original: "Can you visualize the main causes of climate change?"
  Refined: "What are the main causes of climate change?"

- Original: "Tell me about it"
  Refined: [Infer from context or keep as "Please provide more information"]

- Original: "How does photosynthesis work? Create a diagram"
  Refined: "How does photosynthesis work?"

Analyze the following user query:

"{query}"

Return your decisions in a single, valid JSON object with the keys "mode", "response_type", "visualize_graph", and "refined_query". Do not add any other text, just the JSON object.
"""
