"""
Evaluation and testing for the RAG pipeline.
"""

import json
import time
from typing import List, Dict
from vector_store import VectorStore
from retriever import Retriever
from rag_chain import RAGChain
from memory import ConversationMemory


class RAGEvaluator:
    """Evaluates RAG pipeline performance."""
    
    def __init__(self, vector_store: VectorStore):
        """
        Initialize evaluator.
        
        Args:
            vector_store: VectorStore instance
        """
        self.vector_store = vector_store
        self.retriever = Retriever(vector_store)
        self.memory = ConversationMemory()
        self.rag_chain = RAGChain(self.retriever, self.memory)
    
    def evaluate_retrieval(self, query: str, expected_sections: List[str] = None) -> Dict:
        """
        Evaluate retrieval accuracy.
        
        Args:
            query: Test query
            expected_sections: Expected section names in results (optional)
            
        Returns:
            Evaluation metrics
        """
        start_time = time.time()
        results = self.retriever.retrieve(query, k=5)
        retrieval_time = time.time() - start_time
        
        retrieved_sections = [doc.metadata.get('section', '') for doc in results if doc.metadata.get('section')]
        
        metrics = {
            "query": query,
            "num_results": len(results),
            "retrieval_time": retrieval_time,
            "retrieved_sections": retrieved_sections
        }
        
        if expected_sections:
            # Calculate precision/recall if expected sections provided
            matched = sum(1 for sec in expected_sections if any(sec in ret_sec for ret_sec in retrieved_sections))
            precision = matched / len(results) if results else 0
            recall = matched / len(expected_sections) if expected_sections else 0
            
            metrics.update({
                "precision": precision,
                "recall": recall,
                "matched_sections": matched
            })
        
        return metrics
    
    def evaluate_generation(self, query: str, model: str = None) -> Dict:
        """
        Evaluate response generation.
        
        Args:
            query: Test query
            model: LLM model to use
            
        Returns:
            Generation metrics
        """
        start_time = time.time()
        response = self.rag_chain.generate(query, model=model, stream=False)
        generation_time = time.time() - start_time
        
        metrics = {
            "query": query,
            "response": response,
            "response_length": len(response),
            "generation_time": generation_time,
            "tokens_per_second": len(response.split()) / generation_time if generation_time > 0 else 0
        }
        
        return metrics
    
    def evaluate_full_pipeline(self, query: str, model: str = None) -> Dict:
        """
        Evaluate full RAG pipeline.
        
        Args:
            query: Test query
            model: LLM model to use
            
        Returns:
            Full pipeline metrics
        """
        # Clear memory for clean evaluation
        self.rag_chain.clear_memory()
        
        retrieval_metrics = self.evaluate_retrieval(query)
        generation_metrics = self.evaluate_generation(query, model)
        
        total_time = retrieval_metrics["retrieval_time"] + generation_metrics["generation_time"]
        
        return {
            "query": query,
            "retrieval": retrieval_metrics,
            "generation": generation_metrics,
            "total_time": total_time
        }
    
    def run_test_suite(self, test_queries: List[str], model: str = None) -> List[Dict]:
        """
        Run evaluation on a suite of test queries.
        
        Args:
            test_queries: List of test queries
            model: LLM model to use
            
        Returns:
            List of evaluation results
        """
        results = []
        for query in test_queries:
            print(f"Evaluating: {query}")
            result = self.evaluate_full_pipeline(query, model)
            results.append(result)
            self.rag_chain.clear_memory()  # Clear between queries
        
        return results
    
    def print_summary(self, results: List[Dict]):
        """
        Print evaluation summary.
        
        Args:
            results: List of evaluation results
        """
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        total_queries = len(results)
        avg_retrieval_time = sum(r["retrieval"]["retrieval_time"] for r in results) / total_queries
        avg_generation_time = sum(r["generation"]["generation_time"] for r in results) / total_queries
        avg_total_time = sum(r["total_time"] for r in results) / total_queries
        
        print(f"\nTotal Queries: {total_queries}")
        print(f"Average Retrieval Time: {avg_retrieval_time:.3f}s")
        print(f"Average Generation Time: {avg_generation_time:.3f}s")
        print(f"Average Total Time: {avg_total_time:.3f}s")
        
        print("\n" + "-"*60)
        print("Individual Results:")
        print("-"*60)
        
        for i, result in enumerate(results, 1):
            print(f"\n{i}. Query: {result['query']}")
            print(f"   Retrieval: {result['retrieval']['retrieval_time']:.3f}s ({result['retrieval']['num_results']} chunks)")
            print(f"   Generation: {result['generation']['generation_time']:.3f}s")
            print(f"   Total: {result['total_time']:.3f}s")
            print(f"   Response preview: {result['generation']['response'][:100]}...")


# Test QA pairs based on data.txt content
TEST_QUERIES = [
    "What is the hybrid work policy?",
    "How many PTO days do I get if I've worked for 3 years?",
    "What is the dress code?",
    "What are the standard business hours?",
    "How do I report harassment?",
    "What is the password policy?",
    "What happens if I lose my laptop?",
    "How much does the company cover for health insurance?",
    "What is the parental leave policy?",
    "Can I work fully remote?"
]


if __name__ == "__main__":
    # Run evaluation
    print("Loading vector store...")
    vs = VectorStore()
    
    print("Initializing evaluator...")
    evaluator = RAGEvaluator(vs)
    
    print(f"Running evaluation on {len(TEST_QUERIES)} test queries...")
    results = evaluator.run_test_suite(TEST_QUERIES)
    
    evaluator.print_summary(results)
    
    # Save results to file
    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\nResults saved to evaluation_results.json")

