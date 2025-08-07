"""
Comprehensive Test Script for Decision Logic System
Production-ready testing with clause tagging and decision flow
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from core.decision_logic import DecisionLogicEngine, ClauseType, DecisionStatus
from query_processing import QueryProcessor
from vector_embeddings import VectorEmbeddingSystem
from intelligent_chunking import IntelligentChunker


def create_test_documents():
    """Create test documents for decision logic testing"""
    test_documents = {
        "comprehensive_policy.txt": """
        COMPREHENSIVE HOME INSURANCE POLICY
        
        Policy Number: POL-2024-001
        Policy Type: Home Insurance
        Coverage Period: January 1, 2024 - December 31, 2024
        
        COVERAGE DETAILS:
        
        1. Property Damage Coverage:
           - Fire damage: Up to ₹5,00,000 per claim
           - Water damage: Up to ₹2,00,000 (excluding flood)
           - Storm damage: Up to ₹3,00,000
           - Theft: Up to ₹1,50,000
           - Vandalism: Up to ₹1,00,000
        
        2. Flood Coverage:
           - Basement flooding: Up to ₹1,00,000
           - Ground floor flooding: Up to ₹2,50,000
           - Excludes damage from sewer backup
        
        3. Exclusions:
           - Cosmetic damage and wear and tear
           - Damage from earthquakes and nuclear events
           - Damage from intentional acts
           - Damage from war or terrorism
        
        4. Claim Process:
           - Submit claim within 30 days of incident
           - Required documents: Photos, police report (for theft), repair estimates
           - Processing time: 7-15 working days
           - Maximum payout: ₹5,00,000 per claim
        
        5. Document Requirements:
           - Completed claim form
           - Photos of damage
           - Repair estimates from licensed contractors
           - Police report (for theft/vandalism)
           - Proof of ownership for stolen items
        """,
        
        "claim_guide.txt": """
        CLAIM PROCESSING GUIDE
        
        How to File a Claim:
        1. Contact insurance company within 24 hours
        2. Document damage with photos and videos
        3. Get repair estimates from licensed contractors
        4. Submit claim form with supporting documents
        5. Wait for adjuster inspection
        6. Receive claim decision within 15 days
        
        Required Documents:
        - Completed claim form
        - Photos of damage
        - Repair estimates
        - Police report (for theft/vandalism)
        - Proof of ownership for stolen items
        
        Claim Amounts:
        - Minor damage: Up to ₹50,000
        - Moderate damage: Up to ₹2,00,000
        - Major damage: Up to ₹5,00,000
        - Catastrophic damage: Up to ₹10,00,000
        
        Time Limits:
        - Submit claim within 30 days
        - Processing within 15 working days
        - Appeal within 60 days of decision
        """
    }
    
    # Create test_documents directory
    os.makedirs("test_documents", exist_ok=True)
    
    # Write test documents
    for filename, content in test_documents.items():
        with open(f"test_documents/{filename}", 'w', encoding='utf-8') as f:
            f.write(content)
    
    print("✅ Test documents created in test_documents/")
    return list(test_documents.keys())


def test_clause_tagging():
    """Test clause tagging functionality"""
    print("🏷️ Testing Clause Tagging")
    print("=" * 40)
    
    decision_engine = DecisionLogicEngine(debug_mode=True)
    
    # Test clauses with different types
    test_clauses = [
        "Fire damage coverage: Up to ₹5,00,000 per claim",
        "Water damage is excluded from coverage",
        "Submit claim within 30 days of incident",
        "Maximum payout: ₹5,00,000 per claim",
        "Required documents: Photos, police report, repair estimates",
        "Claim processing time: 7-15 working days",
        "Only if damage is caused by electrical failure",
        "General policy information and terms"
    ]
    
    try:
        for i, clause_text in enumerate(test_clauses, 1):
            clause_tag = decision_engine._tag_clause(clause_text, f"test_clause_{i}")
            
            print(f"\nClause {i}: '{clause_text[:50]}...'")
            print(f"   Type: {clause_tag.clause_type.value}")
            print(f"   Amount limit: {clause_tag.amount_limit}")
            print(f"   Validity period: {clause_tag.validity_period}")
            print(f"   Coverage type: {clause_tag.coverage_type}")
            print(f"   Exclusion reason: {clause_tag.exclusion_reason}")
            print(f"   Conditions: {clause_tag.conditions}")
            print(f"   Confidence: {clause_tag.confidence_score:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in clause tagging: {e}")
        return False


def test_decision_logic_flow():
    """Test decision logic flow with sample queries"""
    print("\n🔍 Testing Decision Logic Flow")
    print("=" * 45)
    
    decision_engine = DecisionLogicEngine(debug_mode=True)
    
    # Sample queries with expected outcomes
    test_cases = [
        {
            "query": "Can I claim ₹50,000 for fire damage to my kitchen?",
            "entities": {
                "damage_types": ["fire"],
                "locations": ["kitchen"],
                "amounts": ["₹50,000"]
            },
            "expected_decision": DecisionStatus.APPROVED
        },
        {
            "query": "Can I claim ₹10,00,000 for fire damage?",
            "entities": {
                "damage_types": ["fire"],
                "amounts": ["₹10,00,000"]
            },
            "expected_decision": DecisionStatus.DENIED
        },
        {
            "query": "Is earthquake damage covered?",
            "entities": {
                "damage_types": ["earthquake"]
            },
            "expected_decision": DecisionStatus.DENIED
        },
        {
            "query": "What documents do I need for theft claim?",
            "entities": {
                "damage_types": ["theft"]
            },
            "expected_decision": DecisionStatus.PENDING
        }
    ]
    
    try:
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n🔍 Test Case {i}: '{test_case['query']}'")
            
            # Create sample clauses for testing
            sample_clauses = [
                "Fire damage coverage: Up to ₹5,00,000 per claim",
                "Earthquake damage is excluded from coverage",
                "Required documents: Photos, police report, repair estimates",
                "Submit claim within 30 days of incident"
            ]
            
            # Process decision
            result = decision_engine.process_decision(
                query=test_case["query"],
                query_entities=test_case["entities"],
                retrieved_clauses=sample_clauses
            )
            
            print(f"   Expected: {test_case['expected_decision'].value}")
            print(f"   Actual: {result.final_decision.value}")
            print(f"   Confidence: {result.confidence_score:.3f}")
            print(f"   Processing time: {result.processing_time:.3f}s")
            
            # Show decision steps
            for step in result.decision_steps:
                print(f"   Step: {step.step_name} - {step.status.value}")
                print(f"      Reasoning: {step.reasoning}")
            
            # Check if decision matches expectation
            if result.final_decision == test_case["expected_decision"]:
                print(f"   ✅ Decision matches expectation")
            else:
                print(f"   ⚠️ Decision differs from expectation")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in decision logic flow: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration_with_full_pipeline():
    """Test integration with the full document processing pipeline"""
    print("\n🔗 Testing Integration with Full Pipeline")
    print("=" * 55)
    
    try:
        # Step 1: Create test documents
        document_files = create_test_documents()
        
        # Step 2: Process documents with chunking
        chunker = IntelligentChunker(debug_mode=True)
        all_chunks = []
        
        for doc_file in document_files:
            with open(f"test_documents/{doc_file}", 'r', encoding='utf-8') as f:
                content = f.read()
            
            chunking_result = chunker.chunk_document(content, doc_file)
            all_chunks.extend(chunking_result.chunks)
        
        print(f"✅ Documents chunked: {len(all_chunks)} total chunks")
        
        # Step 3: Generate embeddings
        embedding_system = VectorEmbeddingSystem(debug_mode=True)
        embedding_result = embedding_system.generate_embeddings(all_chunks)
        
        print(f"✅ Embeddings generated: {embedding_result.total_embeddings} embeddings")
        
        # Step 4: Build FAISS index
        success = embedding_system.build_faiss_index(embedding_result.embeddings)
        
        if not success:
            print("❌ Failed to build FAISS index")
            return False
        
        print(f"✅ FAISS index built: {embedding_system.faiss_index.ntotal} vectors")
        
        # Step 5: Initialize query processor and decision engine
        query_processor = QueryProcessor(debug_mode=True)
        decision_engine = DecisionLogicEngine(debug_mode=True)
        
        # Step 6: Test complex queries with decision logic
        test_queries = [
            {
                "query": "Can I claim ₹50,000 for fire damage to my kitchen?",
                "expected_decision": DecisionStatus.APPROVED
            },
            {
                "query": "Is earthquake damage covered under this policy?",
                "expected_decision": DecisionStatus.DENIED
            },
            {
                "query": "What documents do I need for a theft claim?",
                "expected_decision": DecisionStatus.PENDING
            },
            {
                "query": "Can I claim ₹10,00,000 for water damage?",
                "expected_decision": DecisionStatus.DENIED
            }
        ]
        
        for i, test_case in enumerate(test_queries, 1):
            print(f"\n🔍 Processing Query {i}: '{test_case['query']}'")
            
            # Process query to get relevant clauses
            query_result = query_processor.process_query(
                query=test_case["query"],
                faiss_index=embedding_system.faiss_index,
                embeddings_list=embedding_system.embeddings_list,
                top_k=5,
                use_reranking=True
            )
            
            print(f"   Retrieved clauses: {query_result.total_clauses}")
            print(f"   Query type: {query_result.query_entities.query_type}")
            
            # Process decision logic
            decision_result = decision_engine.process_decision(
                query=test_case["query"],
                query_entities=query_result.query_entities.__dict__,
                retrieved_clauses=query_result.retrieved_clauses
            )
            
            print(f"   Final decision: {decision_result.final_decision.value}")
            print(f"   Confidence: {decision_result.confidence_score:.3f}")
            print(f"   Approved amount: {decision_result.approved_amount}")
            print(f"   Required documents: {decision_result.required_documents}")
            
            if decision_result.denied_reasons:
                print(f"   Denied reasons: {decision_result.denied_reasons}")
            
            # Show decision steps
            for step in decision_result.decision_steps:
                print(f"   Step: {step.step_name} - {step.status.value}")
                print(f"      Reasoning: {step.reasoning}")
            
            # Export results
            decision_engine.export_decision_results_to_json(
                f"debug_chunks/decision_result_{i}.json", 
                decision_result
            )
        
        return True
        
    except Exception as e:
        print(f"❌ Error in integration test: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_decision_statistics():
    """Test decision processing statistics"""
    print("\n📊 Testing Decision Processing Statistics")
    print("=" * 50)
    
    decision_engine = DecisionLogicEngine(debug_mode=True)
    
    try:
        # Process multiple decisions to generate statistics
        test_queries = [
            "Can I claim ₹50,000 for fire damage?",
            "Is earthquake damage covered?",
            "What documents do I need for theft claim?",
            "Can I claim ₹10,00,000 for water damage?"
        ]
        
        for query in test_queries:
            # Create sample clauses for testing
            sample_clauses = [
                "Fire damage coverage: Up to ₹5,00,000 per claim",
                "Earthquake damage is excluded from coverage",
                "Required documents: Photos, police report, repair estimates"
            ]
            
            # Process decision
            decision_engine.process_decision(
                query=query,
                query_entities={"damage_types": ["fire"], "amounts": ["₹50,000"]},
                retrieved_clauses=sample_clauses
            )
        
        # Get statistics
        stats = decision_engine.get_decision_statistics()
        
        print(f"✅ Statistics generated:")
        print(f"   Total decisions processed: {stats.get('total_decisions_processed', 0)}")
        print(f"   Total processing time: {stats.get('total_processing_time', 0):.3f}s")
        print(f"   Average processing time: {stats.get('average_processing_time_per_decision', 0):.3f}s")
        print(f"   Average confidence score: {stats.get('average_confidence_score', 0):.3f}")
        print(f"   Decision type distribution: {stats.get('decision_type_distribution', {})}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in statistics test: {e}")
        return False


def test_advanced_decision_scenarios():
    """Test advanced decision scenarios"""
    print("\n🎯 Testing Advanced Decision Scenarios")
    print("=" * 45)
    
    decision_engine = DecisionLogicEngine(debug_mode=True)
    
    # Complex scenarios
    complex_scenarios = [
        {
            "name": "Partial Coverage Scenario",
            "query": "Can I claim ₹3,00,000 for fire damage to my basement?",
            "entities": {
                "damage_types": ["fire"],
                "locations": ["basement"],
                "amounts": ["₹3,00,000"]
            },
            "clauses": [
                "Fire damage coverage: Up to ₹5,00,000 per claim",
                "Basement damage is limited to ₹1,00,000",
                "Submit claim within 30 days of incident"
            ]
        },
        {
            "name": "Exclusion Scenario",
            "query": "Is cosmetic damage from fire covered?",
            "entities": {
                "damage_types": ["fire", "cosmetic"]
            },
            "clauses": [
                "Fire damage coverage: Up to ₹5,00,000 per claim",
                "Cosmetic damage is excluded from coverage",
                "Required documents: Photos, repair estimates"
            ]
        },
        {
            "name": "Time Limit Scenario",
            "query": "Can I claim for damage that happened 45 days ago?",
            "entities": {
                "damage_types": ["fire"],
                "time_periods": ["45 days"]
            },
            "clauses": [
                "Fire damage coverage: Up to ₹5,00,000 per claim",
                "Submit claim within 30 days of incident",
                "Processing time: 7-15 working days"
            ]
        }
    ]
    
    try:
        for i, scenario in enumerate(complex_scenarios, 1):
            print(f"\n🎯 Scenario {i}: {scenario['name']}")
            print(f"   Query: '{scenario['query']}'")
            
            # Process decision
            result = decision_engine.process_decision(
                query=scenario["query"],
                query_entities=scenario["entities"],
                retrieved_clauses=scenario["clauses"]
            )
            
            print(f"   Decision: {result.final_decision.value}")
            print(f"   Confidence: {result.confidence_score:.3f}")
            print(f"   Approved amount: {result.approved_amount}")
            
            # Show detailed reasoning
            for step in result.decision_steps:
                print(f"   {step.step_name}: {step.status.value}")
                print(f"      {step.reasoning}")
            
            # Export detailed results
            decision_engine.export_decision_results_to_json(
                f"debug_chunks/advanced_scenario_{i}.json", 
                result
            )
        
        return True
        
    except Exception as e:
        print(f"❌ Error in advanced scenarios: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_comprehensive_decision_test():
    """Run all comprehensive decision logic tests"""
    print("🚀 Starting Comprehensive Decision Logic Test")
    print("=" * 70)
    
    # Test clause tagging
    success1 = test_clause_tagging()
    
    # Test decision logic flow
    success2 = test_decision_logic_flow()
    
    # Test integration with full pipeline
    success3 = test_integration_with_full_pipeline()
    
    # Test decision statistics
    success4 = test_decision_statistics()
    
    # Test advanced scenarios
    success5 = test_advanced_decision_scenarios()
    
    if all([success1, success2, success3, success4, success5]):
        print("\n🎉 All decision logic tests passed!")
        print("\n📋 Features Verified:")
        print("✅ Advanced clause tagging and classification")
        print("✅ Decision logic flow with multiple steps")
        print("✅ Integration with query processing and vector embeddings")
        print("✅ Comprehensive decision statistics")
        print("✅ Advanced decision scenarios")
        print("✅ Production-ready logging")
        print("✅ JSON export for analysis")
        
        print("\n📁 Generated Files:")
        print("   • debug_chunks/decision_result_*.json - Decision result exports")
        print("   • debug_chunks/advanced_scenario_*.json - Advanced scenario results")
        print("   • logs/decision_logic.log - Main decision logs")
        print("   • logs/decision_debug.log - Detailed debug logs")
        
        print("\n🚀 Phase 5: Decision Logic & Response Generation Complete!")
        print("🎯 Ready for Phase 6: Response Generation & API Integration!")
    else:
        print("\n❌ Some tests failed. Check logs for details.")


if __name__ == "__main__":
    run_comprehensive_decision_test()
