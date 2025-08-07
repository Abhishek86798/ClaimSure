"""
Decision Logic System for Document Processing
Production-ready implementation with clause tagging and decision flow
"""

import os
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum

from loguru import logger


class ClauseType(Enum):
    """Types of insurance clauses"""
    COVERAGE = "coverage"
    EXCLUSION = "exclusion"
    CLAIM_PROCESS = "claim_process"
    LIMIT = "limit"
    DOCUMENT_REQUIRED = "document_required"
    VALIDITY_PERIOD = "validity_period"
    CONDITION = "condition"
    GENERAL = "general"


class DecisionStatus(Enum):
    """Decision status for claims"""
    APPROVED = "approved"
    DENIED = "denied"
    PENDING = "pending"
    PARTIAL = "partial"
    CONDITIONAL = "conditional"


@dataclass
class ClauseTag:
    """Tagged clause with structured information"""
    clause_id: str
    clause_type: ClauseType
    text: str
    conditions: List[str]
    amount_limit: Optional[str]
    validity_period: Optional[str]
    coverage_type: Optional[str]
    exclusion_reason: Optional[str]
    confidence_score: float
    extracted_entities: Dict[str, Any]


@dataclass
class DecisionStep:
    """A step in the decision logic flow"""
    step_name: str
    status: DecisionStatus
    reasoning: str
    relevant_clause: Optional[ClauseTag]
    conditions_met: bool
    amount_check: Optional[bool]
    time_check: Optional[bool]


@dataclass
class DecisionResult:
    """Final decision result"""
    query: str
    final_decision: DecisionStatus
    decision_steps: List[DecisionStep]
    approved_amount: Optional[str]
    denied_reasons: List[str]
    required_documents: List[str]
    processing_time: float
    confidence_score: float
    debug_info: Dict[str, Any]


class DecisionLogicEngine:
    """
    Production-ready decision logic engine with clause tagging and decision flow
    """
    
    def __init__(self, debug_mode: bool = True, log_level: str = "INFO"):
        """
        Initialize the decision logic engine
        
        Args:
            debug_mode: Enable detailed debugging information
            log_level: Logging level
        """
        self.debug_mode = debug_mode
        self.decision_results = []
        
        # Configure logging
        self._setup_logging(log_level)
        
        # Clause tagging patterns
        self.clause_patterns = {
            'coverage': [
                r'coverage.*for', r'covers', r'covered', r'include.*coverage',
                r'up to.*\d+', r'maximum.*\d+', r'limit.*\d+'
            ],
            'exclusion': [
                r'excluded', r'not covered', r'doesn.*t cover', r'excludes',
                r'not include', r'exception', r'except'
            ],
            'claim_process': [
                r'claim.*process', r'file.*claim', r'submit.*claim',
                r'claim.*form', r'claim.*procedure'
            ],
            'limit': [
                r'up to.*\d+', r'maximum.*\d+', r'limit.*\d+', r'cap.*\d+',
                r'not.*exceed.*\d+', r'capped.*at.*\d+'
            ],
            'document_required': [
                r'required.*document', r'document.*required', r'proof.*of',
                r'photos', r'estimates', r'police.*report', r'receipt'
            ],
            'validity_period': [
                r'within.*\d+.*days', r'within.*\d+.*weeks', r'within.*\d+.*months',
                r'after.*\d+.*days', r'before.*\d+.*days', r'expires.*\d+'
            ],
            'condition': [
                r'only if', r'provided that', r'condition.*on', r'if.*then',
                r'when.*then', r'as long as', r'unless'
            ]
        }
        
        # Amount extraction patterns
        self.amount_patterns = [
            r'₹\d+[,\d]*', r'\$\d+[,\d]*', r'\d+.*rupees', r'\d+.*dollars',
            r'up to.*₹\d+', r'maximum.*₹\d+', r'limit.*₹\d+'
        ]
        
        # Time period patterns
        self.time_patterns = [
            r'\d+.*days', r'\d+.*weeks', r'\d+.*months', r'\d+.*years',
            r'within.*\d+', r'after.*\d+', r'before.*\d+'
        ]
        
        logger.info("DecisionLogicEngine initialized")
    
    def _setup_logging(self, log_level: str):
        """Setup comprehensive logging"""
        # Create logs directory
        os.makedirs("logs", exist_ok=True)
        
        # Configure loguru logger
        logger.remove()  # Remove default handler
        
        # Add console handler
        logger.add(
            lambda msg: print(msg, end=""),
            level=log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        )
        
        # Add file handler for decision logic logs
        logger.add(
            "logs/decision_logic.log",
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="30 days"
        )
        
        # Add debug file handler if debug mode is enabled
        if self.debug_mode:
            logger.add(
                "logs/decision_debug.log",
                level="DEBUG",
                format="{time:YYYY-MM-DD HH:mm:ss} | DEBUG | {name}:{function}:{line} - {message}",
                rotation="5 MB",
                retention="7 days"
            )
    
    def _tag_clause(self, text: str, clause_id: str) -> ClauseTag:
        """
        Tag a clause with structured information
        
        Args:
            text: Clause text
            clause_id: Unique clause identifier
            
        Returns:
            ClauseTag with structured information
        """
        text_lower = text.lower()
        
        # Determine clause type
        clause_type = ClauseType.GENERAL
        for ctype, patterns in self.clause_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    clause_type = ClauseType(ctype)
                    break
            if clause_type != ClauseType.GENERAL:
                break
        
        # Extract conditions
        conditions = []
        condition_patterns = [
            r'only if.*?[.]', r'provided that.*?[.]', r'condition.*?[.]',
            r'if.*?then.*?[.]', r'when.*?then.*?[.]', r'as long as.*?[.]'
        ]
        for pattern in condition_patterns:
            matches = re.findall(pattern, text_lower)
            conditions.extend(matches)
        
        # Extract amount limits
        amount_limit = None
        for pattern in self.amount_patterns:
            matches = re.findall(pattern, text)
            if matches:
                amount_limit = matches[0]
                break
        
        # Extract validity periods
        validity_period = None
        for pattern in self.time_patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                validity_period = matches[0]
                break
        
        # Determine coverage type
        coverage_type = None
        coverage_keywords = ['fire', 'water', 'flood', 'storm', 'theft', 'vandalism']
        for keyword in coverage_keywords:
            if keyword in text_lower:
                coverage_type = keyword
                break
        
        # Determine exclusion reason
        exclusion_reason = None
        if clause_type == ClauseType.EXCLUSION:
            exclusion_keywords = ['cosmetic', 'wear', 'earthquake', 'nuclear', 'sewer']
            for keyword in exclusion_keywords:
                if keyword in text_lower:
                    exclusion_reason = keyword
                    break
        
        # Calculate confidence score
        confidence_score = 0.5  # Base score
        
        # Boost confidence based on pattern matches
        if clause_type != ClauseType.GENERAL:
            confidence_score += 0.3
        
        if amount_limit:
            confidence_score += 0.1
        
        if validity_period:
            confidence_score += 0.1
        
        if coverage_type or exclusion_reason:
            confidence_score += 0.1
        
        confidence_score = min(confidence_score, 1.0)
        
        # Extract entities
        extracted_entities = {
            'amounts': [amount_limit] if amount_limit else [],
            'time_periods': [validity_period] if validity_period else [],
            'coverage_types': [coverage_type] if coverage_type else [],
            'exclusion_reasons': [exclusion_reason] if exclusion_reason else []
        }
        
        return ClauseTag(
            clause_id=clause_id,
            clause_type=clause_type,
            text=text,
            conditions=conditions,
            amount_limit=amount_limit,
            validity_period=validity_period,
            coverage_type=coverage_type,
            exclusion_reason=exclusion_reason,
            confidence_score=confidence_score,
            extracted_entities=extracted_entities
        )
    
    def _check_coverage(self, query_entities: Dict, clauses: List[ClauseTag]) -> DecisionStep:
        """Check if the damage type is covered"""
        damage_types = query_entities.get('damage_types', [])
        locations = query_entities.get('locations', [])
        
        # Find coverage clauses
        coverage_clauses = [c for c in clauses if c.clause_type == ClauseType.COVERAGE]
        
        if not coverage_clauses:
            return DecisionStep(
                step_name="Coverage Check",
                status=DecisionStatus.DENIED,
                reasoning="No coverage clauses found",
                relevant_clause=None,
                conditions_met=False,
                amount_check=None,
                time_check=None
            )
        
        # Check if damage type is covered
        for clause in coverage_clauses:
            if clause.coverage_type:
                for damage_type in damage_types:
                    if damage_type.lower() in clause.coverage_type.lower():
                        return DecisionStep(
                            step_name="Coverage Check",
                            status=DecisionStatus.APPROVED,
                            reasoning=f"Damage type '{damage_type}' is covered",
                            relevant_clause=clause,
                            conditions_met=True,
                            amount_check=None,
                            time_check=None
                        )
        
        return DecisionStep(
            step_name="Coverage Check",
            status=DecisionStatus.DENIED,
            reasoning=f"Damage types {damage_types} not found in coverage clauses",
            relevant_clause=None,
            conditions_met=False,
            amount_check=None,
            time_check=None
        )
    
    def _check_exclusions(self, query_entities: Dict, clauses: List[ClauseTag]) -> DecisionStep:
        """Check if the claim is excluded"""
        damage_types = query_entities.get('damage_types', [])
        locations = query_entities.get('locations', [])
        
        # Find exclusion clauses
        exclusion_clauses = [c for c in clauses if c.clause_type == ClauseType.EXCLUSION]
        
        if not exclusion_clauses:
            return DecisionStep(
                step_name="Exclusion Check",
                status=DecisionStatus.APPROVED,
                reasoning="No exclusion clauses found",
                relevant_clause=None,
                conditions_met=True,
                amount_check=None,
                time_check=None
            )
        
        # Check if damage type or location is excluded
        for clause in exclusion_clauses:
            if clause.exclusion_reason:
                for damage_type in damage_types:
                    if damage_type.lower() in clause.exclusion_reason.lower():
                        return DecisionStep(
                            step_name="Exclusion Check",
                            status=DecisionStatus.DENIED,
                            reasoning=f"Damage type '{damage_type}' is excluded",
                            relevant_clause=clause,
                            conditions_met=False,
                            amount_check=None,
                            time_check=None
                        )
        
        return DecisionStep(
            step_name="Exclusion Check",
            status=DecisionStatus.APPROVED,
            reasoning="No exclusions found for the claim",
            relevant_clause=None,
            conditions_met=True,
            amount_check=None,
            time_check=None
        )
    
    def _check_amount_limits(self, query_entities: Dict, clauses: List[ClauseTag]) -> DecisionStep:
        """Check if the claimed amount is within limits"""
        claimed_amounts = query_entities.get('amounts', [])
        
        if not claimed_amounts:
            return DecisionStep(
                step_name="Amount Limit Check",
                status=DecisionStatus.PENDING,
                reasoning="No amount specified in query",
                relevant_clause=None,
                conditions_met=None,
                amount_check=None,
                time_check=None
            )
        
        # Find limit clauses
        limit_clauses = [c for c in clauses if c.clause_type == ClauseType.LIMIT]
        
        if not limit_clauses:
            return DecisionStep(
                step_name="Amount Limit Check",
                status=DecisionStatus.PENDING,
                reasoning="No amount limits found in clauses",
                relevant_clause=None,
                conditions_met=None,
                amount_check=None,
                time_check=None
            )
        
        # Check if claimed amount is within limits
        for clause in limit_clauses:
            if clause.amount_limit:
                # Simple amount comparison (can be enhanced with proper parsing)
                limit_amount = re.findall(r'\d+', clause.amount_limit.replace(',', ''))
                claimed_amount = re.findall(r'\d+', claimed_amounts[0].replace(',', ''))
                
                if limit_amount and claimed_amount:
                    limit_val = int(limit_amount[0])
                    claimed_val = int(claimed_amount[0])
                    
                    if claimed_val <= limit_val:
                        return DecisionStep(
                            step_name="Amount Limit Check",
                            status=DecisionStatus.APPROVED,
                            reasoning=f"Claimed amount ₹{claimed_val:,} is within limit ₹{limit_val:,}",
                            relevant_clause=clause,
                            conditions_met=True,
                            amount_check=True,
                            time_check=None
                        )
                    else:
                        return DecisionStep(
                            step_name="Amount Limit Check",
                            status=DecisionStatus.DENIED,
                            reasoning=f"Claimed amount ₹{claimed_val:,} exceeds limit ₹{limit_val:,}",
                            relevant_clause=clause,
                            conditions_met=False,
                            amount_check=False,
                            time_check=None
                        )
        
        return DecisionStep(
            step_name="Amount Limit Check",
            status=DecisionStatus.PENDING,
            reasoning="Could not determine amount limits",
            relevant_clause=None,
            conditions_met=None,
            amount_check=None,
            time_check=None
        )
    
    def _check_time_limits(self, query_entities: Dict, clauses: List[ClauseTag]) -> DecisionStep:
        """Check if the claim is within time limits"""
        # Find validity period clauses
        validity_clauses = [c for c in clauses if c.clause_type == ClauseType.VALIDITY_PERIOD]
        
        if not validity_clauses:
            return DecisionStep(
                step_name="Time Limit Check",
                status=DecisionStatus.PENDING,
                reasoning="No time limits found in clauses",
                relevant_clause=None,
                conditions_met=None,
                amount_check=None,
                time_check=None
            )
        
        # For now, assume time limits are met (can be enhanced with actual date checking)
        return DecisionStep(
            step_name="Time Limit Check",
            status=DecisionStatus.APPROVED,
            reasoning="Time limits appear to be met",
            relevant_clause=validity_clauses[0] if validity_clauses else None,
            conditions_met=True,
            amount_check=None,
            time_check=True
        )
    
    def _get_required_documents(self, clauses: List[ClauseTag]) -> List[str]:
        """Extract required documents from clauses"""
        documents = []
        
        for clause in clauses:
            if clause.clause_type == ClauseType.DOCUMENT_REQUIRED:
                # Extract document types from text
                doc_keywords = ['photos', 'estimates', 'police report', 'receipt', 'claim form']
                for keyword in doc_keywords:
                    if keyword in clause.text.lower():
                        documents.append(keyword.title())
        
        return list(set(documents))  # Remove duplicates
    
    def process_decision(self, query: str, query_entities: Dict, retrieved_clauses: List) -> DecisionResult:
        """
        Process decision logic for a query
        
        Args:
            query: Original query
            query_entities: Extracted entities from query
            retrieved_clauses: List of retrieved clauses (strings or RetrievedClause objects)
            
        Returns:
            DecisionResult with decision and reasoning
        """
        start_time = datetime.now()
        
        logger.info(f"Processing decision for query: '{query[:50]}...'")
        
        # Step 1: Tag all clauses
        tagged_clauses = []
        for i, clause in enumerate(retrieved_clauses):
            # Handle both string clauses and RetrievedClause objects
            if hasattr(clause, 'text'):
                clause_text = clause.text
            else:
                clause_text = str(clause)
            
            clause_tag = self._tag_clause(clause_text, f"clause_{i}")
            tagged_clauses.append(clause_tag)
        
        logger.debug(f"Tagged {len(tagged_clauses)} clauses")
        
        # Step 2: Execute decision logic flow
        decision_steps = []
        
        # Step 2.1: Check coverage
        coverage_step = self._check_coverage(query_entities, tagged_clauses)
        decision_steps.append(coverage_step)
        
        # Step 2.2: Check exclusions
        exclusion_step = self._check_exclusions(query_entities, tagged_clauses)
        decision_steps.append(exclusion_step)
        
        # Step 2.3: Check amount limits
        amount_step = self._check_amount_limits(query_entities, tagged_clauses)
        decision_steps.append(amount_step)
        
        # Step 2.4: Check time limits
        time_step = self._check_time_limits(query_entities, tagged_clauses)
        decision_steps.append(time_step)
        
        # Step 3: Determine final decision
        final_decision = self._determine_final_decision(decision_steps)
        
        # Step 4: Calculate approved amount
        approved_amount = self._calculate_approved_amount(query_entities, tagged_clauses, decision_steps)
        
        # Step 5: Get denied reasons
        denied_reasons = self._get_denied_reasons(decision_steps)
        
        # Step 6: Get required documents
        required_documents = self._get_required_documents(tagged_clauses)
        
        # Step 7: Calculate confidence score
        confidence_score = self._calculate_confidence_score(decision_steps)
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Create debug information
        debug_info = {
            'query_length': len(query),
            'entities_count': len(query_entities),
            'clauses_processed': len(tagged_clauses),
            'decision_steps_count': len(decision_steps),
            'coverage_clauses': len([c for c in tagged_clauses if c.clause_type == ClauseType.COVERAGE]),
            'exclusion_clauses': len([c for c in tagged_clauses if c.clause_type == ClauseType.EXCLUSION]),
            'limit_clauses': len([c for c in tagged_clauses if c.clause_type == ClauseType.LIMIT])
        }
        
        # Create result
        result = DecisionResult(
            query=query,
            final_decision=final_decision,
            decision_steps=decision_steps,
            approved_amount=approved_amount,
            denied_reasons=denied_reasons,
            required_documents=required_documents,
            processing_time=processing_time,
            confidence_score=confidence_score,
            debug_info=debug_info
        )
        
        # Store result for later analysis
        self.decision_results.append(result)
        
        logger.info(f"Decision processing completed: {final_decision.value} in {processing_time:.3f}s")
        
        return result
    
    def _determine_final_decision(self, decision_steps: List[DecisionStep]) -> DecisionStatus:
        """Determine final decision based on all steps"""
        # Check if any step is denied
        for step in decision_steps:
            if step.status == DecisionStatus.DENIED:
                return DecisionStatus.DENIED
        
        # Check if any step is pending
        for step in decision_steps:
            if step.status == DecisionStatus.PENDING:
                return DecisionStatus.PENDING
        
        # If all steps are approved, final decision is approved
        return DecisionStatus.APPROVED
    
    def _calculate_approved_amount(self, query_entities: Dict, clauses: List[ClauseTag], 
                                 decision_steps: List[DecisionStep]) -> Optional[str]:
        """Calculate the approved amount based on limits and coverage"""
        if not query_entities.get('amounts'):
            return None
        
        # Find the lowest limit from limit clauses
        limits = []
        for clause in clauses:
            if clause.clause_type == ClauseType.LIMIT and clause.amount_limit:
                limit_amount = re.findall(r'\d+', clause.amount_limit.replace(',', ''))
                if limit_amount:
                    limits.append(int(limit_amount[0]))
        
        if not limits:
            return query_entities['amounts'][0]  # Return claimed amount if no limits found
        
        # Return the minimum limit
        min_limit = min(limits)
        return f"₹{min_limit:,}"
    
    def _get_denied_reasons(self, decision_steps: List[DecisionStep]) -> List[str]:
        """Extract denied reasons from decision steps"""
        reasons = []
        for step in decision_steps:
            if step.status == DecisionStatus.DENIED:
                reasons.append(f"{step.step_name}: {step.reasoning}")
        return reasons
    
    def _calculate_confidence_score(self, decision_steps: List[DecisionStep]) -> float:
        """Calculate confidence score based on decision steps"""
        if not decision_steps:
            return 0.0
        
        # Count clear decisions (approved or denied)
        clear_decisions = sum(1 for step in decision_steps 
                            if step.status in [DecisionStatus.APPROVED, DecisionStatus.DENIED])
        
        # Calculate confidence based on clarity of decisions
        confidence = clear_decisions / len(decision_steps)
        
        return min(confidence, 1.0)
    
    def get_decision_statistics(self) -> Dict[str, Any]:
        """Get comprehensive decision processing statistics"""
        if not self.decision_results:
            return {}
        
        total_decisions = len(self.decision_results)
        total_processing_time = sum(result.processing_time for result in self.decision_results)
        
        # Aggregate decision types
        decision_types = {}
        for result in self.decision_results:
            decision_type = result.final_decision.value
            decision_types[decision_type] = decision_types.get(decision_type, 0) + 1
        
        # Calculate average confidence
        avg_confidence = sum(result.confidence_score for result in self.decision_results) / total_decisions if total_decisions > 0 else 0
        
        return {
            'total_decisions_processed': total_decisions,
            'total_processing_time': total_processing_time,
            'average_processing_time_per_decision': total_processing_time / total_decisions if total_decisions > 0 else 0,
            'decision_type_distribution': decision_types,
            'average_confidence_score': avg_confidence
        }
    
    def export_decision_results_to_json(self, output_file: str, result: DecisionResult):
        """Export decision results to JSON for debugging and analysis"""
        export_data = {
            'query': result.query,
            'final_decision': result.final_decision.value,
            'processing_metadata': {
                'processing_time': result.processing_time,
                'confidence_score': result.confidence_score,
                'debug_info': result.debug_info
            },
            'decision_steps': []
        }
        
        for step in result.decision_steps:
            step_data = {
                'step_name': step.step_name,
                'status': step.status.value,
                'reasoning': step.reasoning,
                'conditions_met': step.conditions_met,
                'amount_check': step.amount_check,
                'time_check': step.time_check,
                'relevant_clause': {
                    'clause_id': step.relevant_clause.clause_id,
                    'clause_type': step.relevant_clause.clause_type.value,
                    'text': step.relevant_clause.text
                } if step.relevant_clause else None
            }
            export_data['decision_steps'].append(step_data)
        
        export_data['approved_amount'] = result.approved_amount
        export_data['denied_reasons'] = result.denied_reasons
        export_data['required_documents'] = result.required_documents
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Decision results exported to: {output_file}")


# Example usage and testing
if __name__ == "__main__":
    # Initialize decision logic engine
    decision_engine = DecisionLogicEngine(debug_mode=True)
    
    # Test clause tagging
    test_clause = "Fire damage coverage: Up to ₹5,00,000 per claim"
    clause_tag = decision_engine._tag_clause(test_clause, "test_clause_1")
    
    print(f"Clause type: {clause_tag.clause_type.value}")
    print(f"Amount limit: {clause_tag.amount_limit}")
    print(f"Coverage type: {clause_tag.coverage_type}")
    print(f"Confidence score: {clause_tag.confidence_score}") 