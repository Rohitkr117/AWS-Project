# main.py
import asyncio
import os
import webbrowser
from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc
from config import EMBEDDING_DIM, MAX_TOKEN_SIZE
from agents import UserQueryAgent, LightRAGQueryAgent, GraphVisualizationAgent
from config import WORKING_DIR
from ingest import llm_model_func, embedding_func

# Main application class
class AgenticWorkflow:
    def __init__(self):
        self.rag_instance = None
        self.user_agent = UserQueryAgent()
        self.query_agent = None
        self.viz_agent = GraphVisualizationAgent()

    async def initialize(self):
        """Initializes the main LightRAG instance with the pre-built knowledge base."""
        print("Initializing the main LightRAG instance...")
        try:
            # Initialize LightRAG with the same working directory
            self.rag_instance = LightRAG(
                working_dir=WORKING_DIR,
                llm_model_func=llm_model_func,
                embedding_func=EmbeddingFunc(
                    embedding_dim=EMBEDDING_DIM,
                    max_token_size=MAX_TOKEN_SIZE,
                    func=embedding_func,
                ),
            )
            
            # Initialize storage backends (required for loading existing data)
            await self.rag_instance.initialize_storages()
            
            self.query_agent = LightRAGQueryAgent(self.rag_instance)
            print("LightRAG instance loaded successfully from knowledge base.")
        except Exception as e:
            print(f"Error: Could not load the knowledge base from '{WORKING_DIR}'.")
            print(f"Please run 'python ingest.py' first to create the knowledge base. Error: {e}")
            exit()

    async def run(self):
        """Main application loop."""
        await self.initialize()
        
        if not self.query_agent:
            return
        
        print("\n--- Agentic RAG System is Ready ---")
        print("Type your query, or 'quit' to exit.")
        print("To see a visualization, add 'show me a graph' to your query.\n")
        
        while True:
            user_query = input("You: ")
            
            if user_query.lower() == 'quit':
                break
            
            # 1. UserQueryAgent analyzes the query and refines it
            params = self.user_agent.analyze_query(user_query)
            
            # Extract the refined query
            refined_query = params.get("refined_query", user_query)
            
            if refined_query != user_query:
                print(f"UserQueryAgent: Refined query -> '{refined_query}'")
            
            # 2. LightRAGQueryAgent gets the answer using the REFINED query
            response = await self.query_agent.query(refined_query, params)
            answer = response
            
            print("\n--- Answer ---")
            print(answer)
            print("--------------\n")
            
            # 3. GraphVisualizationAgent creates a graph if requested
            if params.get("visualize_graph", False):
                print("Visualization requested. Generating graph...")
                viz_path = await self.viz_agent.visualize(answer, llm_model_func, embedding_func)
                if viz_path:
                    print(f"Opening visualization in your browser: {viz_path}")
                    webbrowser.open(f"file://{os.path.realpath(viz_path)}")
                else:
                    print("Could not generate visualization.")
            
            print("\nAsk another question or type 'quit'.")

if __name__ == "__main__":
    workflow = AgenticWorkflow()
    try:
        asyncio.run(workflow.run())
    except KeyboardInterrupt:
        print("\nExiting application.")
