# agents.py
import os
import shutil
import json
import asyncio
import webbrowser
from google import genai
from google.genai.types import Type
from lightrag import LightRAG, QueryParam
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import EmbeddingFunc
import networkx as nx
from pyvis.network import Network
from config import (
    GEMINI_API_KEY, LLM_MODEL, EMBEDDING_MODEL, WORKING_DIR, TEMP_VIZ_DIR,
    EMBEDDING_DIM, MAX_TOKEN_SIZE, USER_AGENT_PROMPT
)
from ingest import llm_model_func, embedding_func  # Reuse from ingest script


# Configure GenAI client (NEW library method)
client = genai.Client(api_key=GEMINI_API_KEY)


class UserQueryAgent:
    """Agent 1: Analyzes the user's query to determine RAG parameters."""
    def __init__(self):
        self.client = client
        self.model_name = LLM_MODEL

    from google import genai
from google.genai import types  # Make sure you have this import

# agents.py (updated UserQueryAgent section)

class UserQueryAgent:
    """Agent 1: Analyzes the user's query to determine RAG parameters and refines the query."""
    
    def __init__(self):
        self.client = client
        self.model_name = LLM_MODEL
    
    def analyze_query(self, user_query: str) -> dict:
        """Uses an LLM to classify the query, extract parameters, and refine the query."""
        print("UserQueryAgent: Analyzing query...")
        prompt = USER_AGENT_PROMPT.format(query=user_query)
        
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema={
                        "type": types.Type.OBJECT,
                        "properties": {
                            "mode": {"type": types.Type.STRING},
                            "response_type": {"type": types.Type.STRING},
                            "visualize_graph": {"type": types.Type.BOOLEAN},
                            "refined_query": {"type": types.Type.STRING}
                        },
                        "required": ["mode", "response_type", "visualize_graph", "refined_query"]
                    }
                )
            )
            
            # Parse the JSON response
            params = json.loads(response.text)
            print(f"UserQueryAgent: Parameters extracted -> {params}")
            return params
            
        except Exception as e:
            print(f"UserQueryAgent: Error analyzing query. Falling back to defaults. Error: {e}")
            import traceback
            traceback.print_exc()
            return {
                "mode": "hybrid",
                "response_type": "Multiple Paragraphs",
                "visualize_graph": "graph" in user_query.lower() or "visuali" in user_query.lower(),
                "refined_query": user_query  # Fallback to original query
            }


class LightRAGQueryAgent:
    """Agent 2: Queries the main knowledge graph."""
    def __init__(self, rag_instance: LightRAG):
        self.rag = rag_instance

    async def query(self, user_query: str, params: dict) -> str:
        """Performs the query on the LightRAG instance."""
        print(f"LightRAGQueryAgent: Querying with mode '{params['mode']}' and response_type '{params['response_type']}'...")
        
        # Create query parameters
        query_params = QueryParam(
            mode=params['mode'],
            top_k=60,
            response_type=params['response_type']
        )
        
        # Use aquery method which returns a string directly
        response = await self.rag.aquery(
            user_query,
            param=query_params
        )
        print("LightRAGQueryAgent: Received response.")
        return response


class GraphVisualizationAgent:
    """Agent 3: Creates and visualizes a temporary knowledge graph from text."""
    
    async def visualize(self, text_content: str, llm_model_func, embed_func) -> str:
        """
        Ingests text to a temporary LightRAG instance and generates a visualization.
        Now passes the whole response without chunking for better detail preservation.
        """
        print("GraphVisualizationAgent: Starting visualization process...")
        
        # 1. Setup temporary directory
        if os.path.exists(TEMP_VIZ_DIR):
            shutil.rmtree(TEMP_VIZ_DIR)
        os.makedirs(TEMP_VIZ_DIR)
        
        # 2. Initialize a temporary RAG instance with custom chunking disabled
        temp_rag = LightRAG(
            working_dir=TEMP_VIZ_DIR,
            llm_model_func=llm_model_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=EMBEDDING_DIM,
                max_token_size=MAX_TOKEN_SIZE,
                func=embed_func,
            ),
            # Override chunking to pass whole text as single chunk
            chunk_token_size=32000,  # Very large size to prevent chunking
            chunk_overlap_token_size=0  # No overlap needed for single chunk
        )
        
        # Initialize storages and pipeline
        await temp_rag.initialize_storages()
        await initialize_pipeline_status()
        
        # 3. Ingest the ENTIRE answer text as one chunk to build a mini-graph
        print("GraphVisualizationAgent: Creating temporary knowledge graph from the complete answer...")
        print(f"GraphVisualizationAgent: Processing text length: {len(text_content)} characters")
        
        # Insert the whole response without chunking
        await temp_rag.ainsert(text_content)
        
        # 4. Read the generated graphml file
        graphml_path = os.path.join(TEMP_VIZ_DIR, "graph_chunk_entity_relation.graphml")
        
        if not os.path.exists(graphml_path):
            print("GraphVisualizationAgent: Error - GraphML file not generated.")
            await temp_rag.finalize_storages()
            return None
        
        print(f"GraphVisualizationAgent: Reading graph from {graphml_path}")
        G = nx.read_graphml(graphml_path)
        
        # 5. Convert to PyVis network and save as HTML
        net = Network(
            height="750px", 
            width="100%", 
            bgcolor="#222222", 
            font_color="white", 
            notebook=True, 
            cdn_resources='in_line'
        )
        net.from_nx(G)
        
        # Customize node appearance for better readability
        for node in net.nodes:
            node["title"] = node.get("label", "")  # Show label on hover
            node["label"] = f"{node['id']}" if len(node.get("label", "")) > 15 else node.get("label", "")
            node["shape"] = "dot"
            node["size"] = 15
        
        # Add physics options for better layout
        net.set_options("""
        {
            "physics": {
                "enabled": true,
                "barnesHut": {
                    "gravitationalConstant": -8000,
                    "centralGravity": 0.3,
                    "springLength": 95,
                    "springConstant": 0.04,
                    "damping": 0.09
                }
            }
        }
        """)
        
        output_path = os.path.join(TEMP_VIZ_DIR, "response_graph.html")
        html = net.generate_html()
        
        with open(output_path, mode='w', encoding='utf-8') as fp:
            fp.write(html)
        
        print(f"GraphVisualizationAgent: Visualization saved to {output_path}")
        print(f"GraphVisualizationAgent: Graph contains {len(G.nodes)} nodes and {len(G.edges)} edges")
        
        # Cleanup storages
        await temp_rag.finalize_storages()
        
        return output_path
