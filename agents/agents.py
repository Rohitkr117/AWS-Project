# agents.py
import os
import shutil
import json
import asyncio
import webbrowser
from collections import Counter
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


# agents.py - Enhanced GraphVisualizationAgent

class GraphVisualizationAgent:
    """Agent 3: Creates and visualizes a knowledge-dense graph from text."""
    
    async def visualize(self, text_content: str, llm_model_func, embed_func) -> str:
        """
        Creates a knowledge-dense visualization with clean entity descriptions 
        and relationship metadata displayed.
        """
        print("GraphVisualizationAgent: Starting visualization process...")
        
        # 1. Setup temporary directory
        if os.path.exists(TEMP_VIZ_DIR):
            shutil.rmtree(TEMP_VIZ_DIR)
        os.makedirs(TEMP_VIZ_DIR)
        
        # 2. Initialize with enhanced extraction parameters
        temp_rag = LightRAG(
            working_dir=TEMP_VIZ_DIR,
            llm_model_func=llm_model_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=EMBEDDING_DIM,
                max_token_size=MAX_TOKEN_SIZE,
                func=embed_func,
            ),
            chunk_token_size=32000,  # Process whole response
            chunk_overlap_token_size=0,
            addon_params={
                "entity_types": ["organization", "person", "geo", "event", 
                                 "technology", "product", "concept", "metric"],
                "gleaning_num": 2,  # Retry extraction for richer data
            }
        )
        
        await temp_rag.initialize_storages()
        await initialize_pipeline_status()
        
        # 3. Ingest complete text
        print("GraphVisualizationAgent: Extracting entities and relationships...")
        print(f"GraphVisualizationAgent: Processing text length: {len(text_content)} characters")
        
        await temp_rag.ainsert(text_content)
        
        # 4. Read GraphML with all metadata
        graphml_path = os.path.join(TEMP_VIZ_DIR, "graph_chunk_entity_relation.graphml")
        
        if not os.path.exists(graphml_path):
            print("GraphVisualizationAgent: Error - GraphML file not generated.")
            await temp_rag.finalize_storages()
            return None
        
        print(f"GraphVisualizationAgent: Reading graph with metadata from {graphml_path}")
        G = nx.read_graphml(graphml_path)
        
        # 5. Create enriched PyVis network
        net = Network(
            height="800px", 
            width="100%", 
            bgcolor="#1a1a1a", 
            font_color="white",
            notebook=True,
            cdn_resources='in_line',
            directed=True  # Show direction of relationships
        )
        
        # 6. Add nodes with clean descriptions
        print("GraphVisualizationAgent: Enriching visualization with metadata...")
        
        for node_id, node_data in G.nodes(data=True):
            # Extract entity information from GraphML attributes
            entity_name = node_data.get('entity_name', node_id)
            entity_type = node_data.get('entity_type', 'unknown')
            description = node_data.get('description', 'No description available')
            
            # Clean hover text - just the description
            hover_text = f"{entity_name} ({entity_type}): {description}"
            
            # Color nodes by entity type for better visualization
            color_map = {
                'person': '#FF6B6B',
                'organization': '#4ECDC4',
                'geo': '#45B7D1',
                'event': '#FFA07A',
                'technology': '#98D8C8',
                'product': '#F7DC6F',
                'concept': '#BB8FCE',
                'metric': '#85C1E2',
                'unknown': '#95A5A6'
            }
            
            node_color = color_map.get(entity_type.lower(), '#95A5A6')
            
            # Add node with metadata
            net.add_node(
                node_id,
                label=entity_name if len(entity_name) <= 20 else entity_name[:17] + '...',
                title=hover_text,  # Clean hover tooltip
                color=node_color,
                shape='dot',
                size=20,
                borderWidth=2,
                borderWidthSelected=4,
                font={'size': 14, 'color': 'white'}
            )
        
        # 7. Add edges with clean relationship descriptions
        for source, target, edge_data in G.edges(data=True):
            # Extract relationship metadata from GraphML
            relationship_desc = edge_data.get('description', 'related to')
            keywords = edge_data.get('keywords', '')
            strength = edge_data.get('weight', edge_data.get('strength', 5))
            
            # Try to parse strength as float
            try:
                strength_value = float(strength)
            except (ValueError, TypeError):
                strength_value = 5.0
            
            # Clean edge hover text - just the relationship description
            source_name = G.nodes[source].get('entity_name', source)
            target_name = G.nodes[target].get('entity_name', target)
            edge_hover = f"{relationship_desc}"
            
            # Edge width based on relationship strength
            edge_width = max(1, strength_value / 2)
            
            # Edge color based on strength (stronger = more vibrant)
            if strength_value >= 8:
                edge_color = '#00FF00'  # Strong - Green
            elif strength_value >= 6:
                edge_color = '#FFFF00'  # Medium - Yellow
            elif strength_value >= 4:
                edge_color = '#FFA500'  # Weak - Orange
            else:
                edge_color = '#FF6347'  # Very weak - Red
            
            net.add_edge(
                source,
                target,
                title=edge_hover,  # Clean hover tooltip
                label=keywords.split(',')[0] if keywords else '',  # Show primary keyword
                width=edge_width,
                color=edge_color,
                arrows='to',
                # smooth={'type': 'curvedCW', 'roundness': 0.0}
            )
        
        # 8. Configure physics for better layout
        net.set_options("""
        {
            "physics": {
                "enabled": true,
                "barnesHut": {
                    "gravitationalConstant": -10000,
                    "centralGravity": 0.3,
                    "springLength": 150,
                    "springConstant": 0.04,
                    "damping": 0.09,
                    "avoidOverlap": 0.2
                },
                "minVelocity": 0.75,
                "solver": "barnesHut",
                "timestep": 0.5,
                "stabilization": {
                    "enabled": true,
                    "iterations": 1000
                }
            },
            "interaction": {
                "hover": true,
                "tooltipDelay": 100,
                "navigationButtons": true,
                "keyboard": true
            },
            "nodes": {
                "borderWidth": 2,
                "borderWidthSelected": 4,
                "font": {
                    "size": 14,
                    "face": "arial"
                }
            },
            "edges": {
                "font": {
                    "size": 12,
                    "align": "middle"
                },
                "arrows": {
                    "to": {
                        "enabled": true,
                        "scaleFactor": 0.5
                    }
                }
            }
        }
        """)
        
        # 9. Save HTML (no legend)
        output_path = os.path.join(TEMP_VIZ_DIR, "response_graph.html")
        
        # Generate HTML
        html = net.generate_html()
        
        with open(output_path, mode='w', encoding='utf-8') as fp:
            fp.write(html)
        
        print(f"GraphVisualizationAgent: Knowledge-dense visualization saved to {output_path}")
        print(f"GraphVisualizationAgent: Graph contains {len(G.nodes)} entities and {len(G.edges)} relationships")
        
        # Print metadata statistics
        entity_types = [G.nodes[n].get('entity_type', 'unknown') for n in G.nodes]
        print(f"GraphVisualizationAgent: Entity type distribution: {dict(Counter(entity_types))}")
        
        await temp_rag.finalize_storages()
        
        return output_path


