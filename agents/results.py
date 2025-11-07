from ragas import evaluate, EvaluationDataset
from ragas.metrics import Faithfulness, AnswerRelevancy, LLMContextPrecisionWithoutReference, LLMContextRecall
from ragas.llms import LangchainLLMWrapper
from langchain_google_genai import ChatGoogleGenerativeAI
import pandas as pd
import asyncio

# Test queries covering different complexity levels
test_queries = [
    # Simple factual (should trigger naive mode)
    "What is the main topic of the document?",
    "Who is the author?",
    
    # Complex multi-hop (should trigger hybrid mode)
    "How do the relationships between A, B, and C influence the outcome of X?",
    "Compare and contrast the methodologies used in sections 2 and 4",
    
    # Relationship-focused (should trigger mix mode)
    "What entities are connected to the main concept?",
    "Describe the network of relationships around topic Y",
    
    # Add 10-15 more queries relevant to your knowledge base
]

# Setup evaluator
evaluator_llm = LangchainLLMWrapper(
    ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp")
)

metrics = [
    Faithfulness(),
    AnswerRelevancy(), 
    LLMContextPrecisionWithoutReference(),
    LLMContextRecall()
]

# Initialize metrics
for metric in metrics:
    if hasattr(metric, 'llm'):
        metric.llm = evaluator_llm

async def evaluate_system(queries, use_agentic=True):
    """Evaluate with or without agentic workflow"""
    dataset = []
    
    for query in queries:
        if use_agentic:
            # Your full agentic system
            from main import AgenticWorkflow
            workflow = AgenticWorkflow()
            await workflow.initialize()
            
            # Get mode classification
            params = workflow.user_agent.analyze_query(query)
            refined_query = params.get("refined_query", query)
            
            # Query with selected mode
            response = await workflow.query_agent.query(refined_query, params)
            
            # Extract contexts (you'll need to modify LightRAGQueryAgent to return these)
            # For now, approximate by querying retriever directly
            contexts = []  # TODO: Extract from LightRAG retriever
            
        else:
            # Baseline: fixed naive mode, no query refinement
            from lightrag import LightRAG, QueryParam
            # Initialize baseline RAG
            response = await rag.aquery(query, param=QueryParam(mode="naive"))
            contexts = []  # TODO: Extract contexts
        
        dataset.append({
            "user_input": query,
            "retrieved_contexts": contexts,
            "response": response
        })
    
    eval_dataset = EvaluationDataset.from_list(dataset)
    results = evaluate(dataset=eval_dataset, metrics=metrics, llm=evaluator_llm)
    return results

# Run evaluation
print("Evaluating Agentic System...")
agentic_results = asyncio.run(evaluate_system(test_queries, use_agentic=True))

print("Evaluating Baseline (Naive Mode)...")
baseline_results = asyncio.run(evaluate_system(test_queries, use_agentic=False))

# Compare
comparison = pd.DataFrame({
    'Metric': ['Faithfulness', 'Answer Relevancy', 'Context Precision', 'Context Recall'],
    'Agentic RAG': [
        agentic_results['faithfulness'],
        agentic_results['answer_relevancy'],
        agentic_results['llm_context_precision_without_reference'],
        agentic_results['llm_context_recall']
    ],
    'Baseline': [
        baseline_results['faithfulness'],
        baseline_results['answer_relevancy'],
        baseline_results['llm_context_precision_without_reference'],
        baseline_results['llm_context_recall']
    ]
})

comparison['Improvement (%)'] = ((comparison['Agentic RAG'] - comparison['Baseline']) / comparison['Baseline'] * 100).round(2)

print("\n=== Evaluation Results ===")
print(comparison.to_markdown(index=False))

