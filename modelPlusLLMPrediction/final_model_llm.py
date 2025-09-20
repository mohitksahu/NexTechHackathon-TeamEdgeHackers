#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final Model LLM Test Script for MIL SHIELD
Complete pipeline: Dataset → ML Models → JSON → TinyLlama → Decision
"""

import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime
import os
import sys
import yaml
import argparse
from typing import Dict, List, Any

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from core.preprocessor import Preprocessor
from core.policy_engine import PolicyEngine
from core.llm_agent import LLMAgent
from core.decision_maker import DecisionMaker
from core.ml_models import MLModels

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FinalModelLLMTester:
    """Complete testing pipeline for ML models and LLM integration"""
    
    def __init__(self):
        self.preprocessor = Preprocessor()
        self.policy_engine = PolicyEngine(config_path="configs/thresholds.yaml")
        self.llm_agent = LLMAgent(config_path="configs/llm_config.yaml")
        self.decision_maker = DecisionMaker(policy_engine=self.policy_engine, llm_agent=self.llm_agent)
        self.ml_models = MLModels()
        self.results = []
    
    def print_stage_header(self, stage_num: int, title: str, description: str):
        """Print formatted stage header"""
        print(f"\n{'='*80}")
        print(f"🔬 STAGE {stage_num}: {title}")
        print(f"📋 {description}")
        print(f"{'='*80}")
    
    def print_substage(self, title: str, status: str = ""):
        """Print formatted substage"""
        status_emoji = "✅" if status == "success" else "🔄" if status == "processing" else "📊"
        print(f"\n{status_emoji} {title}")
        print("-" * 60)
    
    def load_dataset(self, dataset_path: str, max_events: int = None) -> pd.DataFrame:
        """Stage 1: Load and validate dataset"""
        self.print_stage_header(1, "DATASET LOADING", "Loading and validating input dataset")
        
        try:
            # Determine file type and load
            if dataset_path.endswith('.csv'):
                df = pd.read_csv(dataset_path)
                print(f"📁 Loaded CSV file: {dataset_path}")
            elif dataset_path.endswith('.json'):
                df = pd.read_json(dataset_path)
                print(f"📁 Loaded JSON file: {dataset_path}")
            elif dataset_path.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(dataset_path)
                print(f"📁 Loaded Excel file: {dataset_path}")
            else:
                raise ValueError("❌ Unsupported file format. Use CSV, JSON, or Excel.")
            
            # Dataset info
            print(f"📊 Total records: {len(df)}")
            print(f"📋 Columns: {list(df.columns)}")
            
            # Limit events if specified
            if max_events and len(df) > max_events:
                df = df.head(max_events)
                print(f"🔢 Limited to first {max_events} events for testing")
            
            # Check required columns
            required_cols = ['src_ip', 'dst_ip', 'src_port', 'dst_port', 'protocol']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                print(f"⚠️  Missing columns (will use defaults): {missing_cols}")
                for col in missing_cols:
                    if col == 'protocol':
                        df[col] = 'TCP'
                    elif 'port' in col:
                        df[col] = 80
                    else:
                        df[col] = 'Unknown'
            
            print(f"✅ Dataset loaded and validated successfully")
            return df
            
        except Exception as e:
            print(f"❌ Failed to load dataset: {e}")
            raise
    
    def prepare_ml_features(self, df: pd.DataFrame) -> np.ndarray:
        """Stage 2: Feature preparation for ML models"""
        self.print_stage_header(2, "FEATURE PREPARATION", "Preparing features for ML models (Random Forest + Autoencoder)")
        
        try:
            features = []
            print(f"🔄 Processing {len(df)} events for feature extraction...")
            
            for idx, row in df.iterrows():
                # Protocol encoding (one-hot)
                protocol = str(row.get('protocol', 'TCP')).upper()
                protocol_features = [0] * 8  # TCP, UDP, HTTP, HTTPS, DNS, SSH, RDP, SMB
                
                if 'TCP' in protocol:
                    protocol_features[0] = 1
                elif 'UDP' in protocol:
                    protocol_features[1] = 1
                elif 'HTTP' in protocol and 'HTTPS' not in protocol:
                    protocol_features[2] = 1
                elif 'HTTPS' in protocol:
                    protocol_features[3] = 1
                elif 'DNS' in protocol:
                    protocol_features[4] = 1
                elif 'SSH' in protocol:
                    protocol_features[5] = 1
                elif 'RDP' in protocol:
                    protocol_features[6] = 1
                elif 'SMB' in protocol:
                    protocol_features[7] = 1
                
                # Numerical features
                feature_vector = [
                    float(row.get('src_port', 80)),
                    float(row.get('dst_port', 80)),
                    float(row.get('packet_count', 100)),
                    float(row.get('byte_count', 50000)),
                    float(row.get('duration', 60))
                ] + protocol_features
                
                features.append(feature_vector)
                
                # Progress indicator
                if (idx + 1) % 50 == 0:
                    print(f"   Processed {idx + 1}/{len(df)} events...")
            
            features_array = np.array(features)
            
            print(f"📊 Feature matrix shape: {features_array.shape}")
            print(f"🎯 Features per event: {features_array.shape[1]}")
            print(f"   - Numerical features: 5 (ports, packets, bytes, duration)")
            print(f"   - Protocol features: 8 (one-hot encoded)")
            print(f"✅ Feature preparation completed")
            
            return features_array
            
        except Exception as e:
            print(f"❌ Feature preparation failed: {e}")
            raise
    
    def run_ml_analysis(self, features: np.ndarray) -> List[Dict[str, Any]]:
        """Stage 3: ML model analysis (Random Forest + Autoencoder)"""
        self.print_stage_header(3, "ML MODEL ANALYSIS", "Running Random Forest classification and Autoencoder anomaly detection")
        
        try:
            ml_results = []
            print(f"🔄 Analyzing {len(features)} events with ML models...")
            
            for idx, feature_vector in enumerate(features):
                # Reshape for single prediction
                single_feature = feature_vector.reshape(1, -1)
                
                # Get ML predictions
                try:
                    ml_prediction = self.ml_models.predict(single_feature)
                except Exception as e:
                    print(f"⚠️  ML prediction failed for event {idx}: {e}")
                    # Default prediction
                    ml_prediction = {
                        'random_forest': {'label': 'unknown', 'confidence': 0.5},
                        'autoencoder': {'anomaly_score': 0.5},
                        'combined_score': 0.5
                    }
                
                ml_results.append(ml_prediction)
                
                # Progress indicator
                if (idx + 1) % 25 == 0:
                    print(f"   Analyzed {idx + 1}/{len(features)} events...")
            
            # Summary statistics
            rf_labels = [result['random_forest']['label'] for result in ml_results]
            label_counts = {label: rf_labels.count(label) for label in set(rf_labels)}
            
            avg_anomaly = np.mean([result['autoencoder']['anomaly_score'] for result in ml_results])
            
            print(f"\n📊 ML Analysis Summary:")
            print(f"   Random Forest Classifications:")
            for label, count in label_counts.items():
                print(f"     {label}: {count} ({count/len(ml_results)*100:.1f}%)")
            print(f"   Average Anomaly Score: {avg_anomaly:.3f}")
            print(f"✅ ML analysis completed")
            
            return ml_results
            
        except Exception as e:
            print(f"❌ ML analysis failed: {e}")
            raise
    
    def create_json_for_llm(self, df: pd.DataFrame, ml_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Stage 4: Create JSON format for LLM analysis"""
        self.print_stage_header(4, "JSON PREPARATION", "Creating structured JSON data for TinyLlama analysis")
        
        try:
            json_data = []
            print(f"🔄 Creating JSON format for {len(df)} events...")
            
            for idx, (_, row) in enumerate(df.iterrows()):
                if idx < len(ml_results):
                    ml_result = ml_results[idx]
                    
                    # Create structured JSON for LLM
                    event_json = {
                        "event_id": row.get('event_id', f'EVENT_{idx:04d}'),
                        "timestamp": row.get('timestamp', datetime.now().isoformat()),
                        "network_details": {
                            "source_ip": row.get('src_ip', 'Unknown'),
                            "destination_ip": row.get('dst_ip', 'Unknown'),
                            "source_port": int(row.get('src_port', 80)),
                            "destination_port": int(row.get('dst_port', 80)),
                            "protocol": row.get('protocol', 'TCP'),
                            "packet_count": int(row.get('packet_count', 100)),
                            "byte_count": int(row.get('byte_count', 50000)),
                            "duration": float(row.get('duration', 60))
                        },
                        "ml_analysis_results": {
                            "random_forest": {
                                "classification": ml_result['random_forest']['label'],
                                "confidence_score": round(ml_result['random_forest']['confidence'], 3),
                                "threat_probability": round(ml_result['random_forest']['confidence'] if ml_result['random_forest']['label'] == 'malicious' else 1 - ml_result['random_forest']['confidence'], 3)
                            },
                            "autoencoder": {
                                "anomaly_score": round(ml_result['autoencoder']['anomaly_score'], 3),
                                "anomaly_threshold": 0.5,
                                "is_anomalous": ml_result['autoencoder']['anomaly_score'] > 0.5
                            },
                            "combined_assessment": {
                                "overall_score": round(ml_result['combined_score'], 3),
                                "risk_level": self._determine_risk_level(ml_result)
                            }
                        },
                        "context_information": {
                            "event_description": row.get('description', 'Network traffic analysis'),
                            "true_label": row.get('true_label', row.get('label', 'unknown')),
                            "analysis_timestamp": datetime.now().isoformat()
                        }
                    }
                    
                    json_data.append(event_json)
                
                # Progress indicator
                if (idx + 1) % 25 == 0:
                    print(f"   Created JSON for {idx + 1}/{len(df)} events...")
            
            # Sample JSON display
            print(f"\n📋 Sample JSON structure:")
            if json_data:
                sample_json = json_data[0]
                print(json.dumps({
                    "event_id": sample_json["event_id"],
                    "network_details": sample_json["network_details"],
                    "ml_analysis_results": sample_json["ml_analysis_results"]
                }, indent=2))
            
            print(f"✅ JSON preparation completed - {len(json_data)} events ready for LLM")
            return json_data
            
        except Exception as e:
            print(f"❌ JSON preparation failed: {e}")
            raise
    
    def _determine_risk_level(self, ml_result: Dict[str, Any]) -> str:
        """Determine risk level based on ML results"""
        rf_conf = ml_result['random_forest']['confidence']
        rf_label = ml_result['random_forest']['label']
        anomaly_score = ml_result['autoencoder']['anomaly_score']
        
        if rf_label == 'malicious' and rf_conf > 0.8:
            return 'HIGH'
        elif anomaly_score > 0.7:
            return 'HIGH'
        elif rf_label == 'malicious' or anomaly_score > 0.5:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def llm_analysis_and_decisions(self, json_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Stage 5: TinyLlama analysis and decision making"""
        self.print_stage_header(5, "TINYLLAMA ANALYSIS", "TinyLlama threat analysis, verification, and prevention recommendations")
        
        try:
            llm_decisions = []
            print(f"🦙 TinyLlama Model: {self.llm_agent.model_name}")
            print(f"🤖 LLM Mode: {self.llm_agent.mode}")
            print(f"🔄 Processing {len(json_data)} events through TinyLlama...")
            
            for idx, event_json in enumerate(json_data):
                try:
                    # Prepare context for LLM
                    llm_context = {
                        'event': {
                            'event_id': event_json['event_id'],
                            'src_ip': event_json['network_details']['source_ip'],
                            'dst_ip': event_json['network_details']['destination_ip'],
                            'timestamp': event_json['timestamp'],
                            'protocol': event_json['network_details']['protocol'],
                            'description': event_json['context_information']['event_description']
                        },
                        'ml_analysis': event_json['ml_analysis_results'],
                        'policy_recommendation': {
                            'action': 'analyze_with_llm',
                            'reason': 'Complex case requiring LLM analysis'
                        }
                    }
                    
                    # Get LLM decision
                    llm_decision = self.llm_agent.reason(llm_context)
                    
                    # Create comprehensive decision record
                    decision_record = {
                        "event_id": event_json['event_id'],
                        "ml_verification": {
                            "ml_classification": event_json['ml_analysis_results']['random_forest']['classification'],
                            "ml_confidence": event_json['ml_analysis_results']['random_forest']['confidence_score'],
                            "anomaly_detected": event_json['ml_analysis_results']['autoencoder']['is_anomalous'],
                            "llm_agrees_with_ml": self._check_ml_llm_agreement(event_json['ml_analysis_results'], llm_decision)
                        },
                        "llm_analysis": {
                            "threat_assessment": llm_decision.get('threat_level', 'medium'),
                            "recommended_action": llm_decision.get('action', 'investigate'),
                            "confidence_level": round(llm_decision.get('confidence', 0.7), 3),
                            "reasoning": llm_decision.get('reasoning', 'No detailed reasoning available'),
                            "verification_status": self._verify_ml_with_llm(event_json['ml_analysis_results'], llm_decision)
                        },
                        "prevention_recommendations": {
                            "immediate_actions": self._get_immediate_actions(llm_decision),
                            "prevention_strategies": llm_decision.get('prevention_strategies', []),
                            "long_term_measures": self._get_long_term_measures(event_json, llm_decision),
                            "early_detection_tips": self._get_early_detection_tips(event_json)
                        },
                        "decision_summary": {
                            "final_action": llm_decision.get('action', 'investigate'),
                            "priority_level": self._determine_priority(event_json['ml_analysis_results'], llm_decision),
                            "requires_human_review": self._needs_human_review(event_json['ml_analysis_results'], llm_decision),
                            "automated_response": self._can_automate(llm_decision)
                        },
                        "analysis_metadata": {
                            "processing_timestamp": datetime.now().isoformat(),
                            "model_versions": {
                                "random_forest": "v1.0",
                                "autoencoder": "v1.0", 
                                "tinyllama": self.llm_agent.model_name
                            }
                        }
                    }
                    
                    llm_decisions.append(decision_record)
                    
                    # Progress and status updates
                    if (idx + 1) % 10 == 0:
                        print(f"   Processed {idx + 1}/{len(json_data)} events...")
                        
                    # Show sample analysis
                    if idx == 0:
                        self.print_substage("Sample LLM Analysis", "success")
                        print(f"Event: {decision_record['event_id']}")
                        print(f"ML Classification: {decision_record['ml_verification']['ml_classification']}")
                        print(f"LLM Threat Level: {decision_record['llm_analysis']['threat_assessment']}")
                        print(f"Recommended Action: {decision_record['llm_analysis']['recommended_action']}")
                        print(f"Prevention Strategies: {decision_record['prevention_recommendations']['prevention_strategies']}")
                
                except Exception as e:
                    print(f"⚠️  LLM analysis failed for event {idx}: {e}")
                    # Create fallback decision
                    fallback_decision = self._create_fallback_decision(event_json, idx)
                    llm_decisions.append(fallback_decision)
            
            # Analysis summary
            self._print_llm_summary(llm_decisions)
            print(f"✅ TinyLlama analysis completed")
            
            return llm_decisions
            
        except Exception as e:
            print(f"❌ LLM analysis failed: {e}")
            raise
    
    def _check_ml_llm_agreement(self, ml_results: Dict[str, Any], llm_decision: Dict[str, Any]) -> bool:
        """Check if ML and LLM agree on threat assessment"""
        ml_label = ml_results['random_forest']['classification']
        ml_conf = ml_results['random_forest']['confidence_score']
        llm_action = llm_decision.get('action', 'investigate')
        
        if ml_label == 'malicious' and ml_conf > 0.7:
            return llm_action in ['block', 'quarantine', 'escalate']
        elif ml_label == 'benign' and ml_conf > 0.7:
            return llm_action in ['monitor', 'investigate']
        else:
            return llm_action in ['investigate', 'quarantine']
    
    def _verify_ml_with_llm(self, ml_results: Dict[str, Any], llm_decision: Dict[str, Any]) -> str:
        """Verify ML results with LLM decision"""
        agreement = self._check_ml_llm_agreement(ml_results, llm_decision)
        
        if agreement:
            return "VERIFIED - LLM confirms ML assessment"
        else:
            return "DISPUTED - LLM disagrees with ML assessment"
    
    def _get_immediate_actions(self, llm_decision: Dict[str, Any]) -> List[str]:
        """Get immediate actions based on LLM decision"""
        action = llm_decision.get('action', 'investigate')
        threat_level = llm_decision.get('threat_level', 'medium')
        
        immediate_actions = []
        
        if action == 'block':
            immediate_actions = ["Block source IP immediately", "Alert security team", "Log all related traffic"]
        elif action == 'quarantine':
            immediate_actions = ["Isolate affected systems", "Preserve evidence", "Initiate incident response"]
        elif action == 'escalate':
            immediate_actions = ["Notify senior security staff", "Activate incident response team", "Increase monitoring"]
        else:
            immediate_actions = ["Continue monitoring", "Gather additional evidence", "Document findings"]
        
        if threat_level == 'critical':
            immediate_actions.append("Consider emergency protocols")
        
        return immediate_actions
    
    def _get_long_term_measures(self, event_json: Dict[str, Any], llm_decision: Dict[str, Any]) -> List[str]:
        """Get long-term prevention measures"""
        protocol = event_json['network_details']['protocol']
        threat_level = llm_decision.get('threat_level', 'medium')
        
        measures = [
            "Regular security awareness training",
            "Update intrusion detection signatures",
            "Review and update firewall rules"
        ]
        
        if protocol in ['SSH', 'RDP']:
            measures.extend([
                "Implement multi-factor authentication",
                "Use VPN for remote access",
                "Regular password policy reviews"
            ])
        elif protocol in ['HTTP', 'HTTPS']:
            measures.extend([
                "Web application security scanning",
                "SSL/TLS certificate management",
                "Content filtering implementation"
            ])
        
        if threat_level in ['high', 'critical']:
            measures.extend([
                "Network segmentation review",
                "Zero-trust architecture evaluation",
                "Advanced threat detection deployment"
            ])
        
        return measures
    
    def _get_early_detection_tips(self, event_json: Dict[str, Any]) -> List[str]:
        """Get early detection tips based on event characteristics"""
        protocol = event_json['network_details']['protocol']
        packet_count = event_json['network_details']['packet_count']
        
        tips = [
            "Monitor for unusual traffic patterns",
            "Set up alerts for suspicious IP addresses",
            "Implement behavioral analysis"
        ]
        
        if packet_count > 1000:
            tips.extend([
                "Monitor for high-volume traffic anomalies",
                "Set packet count thresholds",
                "Implement rate limiting"
            ])
        
        if protocol == 'DNS':
            tips.extend([
                "Monitor DNS query patterns",
                "Watch for DNS tunneling indicators",
                "Implement DNS filtering"
            ])
        
        return tips
    
    def _determine_priority(self, ml_results: Dict[str, Any], llm_decision: Dict[str, Any]) -> str:
        """Determine priority level"""
        threat_level = llm_decision.get('threat_level', 'medium')
        ml_conf = ml_results['random_forest']['confidence_score']
        anomaly_score = ml_results['autoencoder']['anomaly_score']
        
        if threat_level == 'critical' or (ml_conf > 0.9 and anomaly_score > 0.8):
            return 'CRITICAL'
        elif threat_level == 'high' or ml_conf > 0.8:
            return 'HIGH'
        elif threat_level == 'medium' or ml_conf > 0.6:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _needs_human_review(self, ml_results: Dict[str, Any], llm_decision: Dict[str, Any]) -> bool:
        """Determine if human review is needed"""
        agreement = self._check_ml_llm_agreement(ml_results, llm_decision)
        llm_conf = llm_decision.get('confidence', 0.7)
        
        return not agreement or llm_conf < 0.6 or llm_decision.get('threat_level') == 'critical'
    
    def _can_automate(self, llm_decision: Dict[str, Any]) -> bool:
        """Determine if response can be automated"""
        action = llm_decision.get('action', 'investigate')
        confidence = llm_decision.get('confidence', 0.7)
        
        return action in ['monitor', 'investigate'] and confidence > 0.7
    
    def _create_fallback_decision(self, event_json: Dict[str, Any], idx: int) -> Dict[str, Any]:
        """Create fallback decision when LLM fails"""
        return {
            "event_id": event_json['event_id'],
            "ml_verification": {
                "ml_classification": event_json['ml_analysis_results']['random_forest']['classification'],
                "ml_confidence": event_json['ml_analysis_results']['random_forest']['confidence_score'],
                "anomaly_detected": event_json['ml_analysis_results']['autoencoder']['is_anomalous'],
                "llm_agrees_with_ml": None
            },
            "llm_analysis": {
                "threat_assessment": "medium",
                "recommended_action": "investigate",
                "confidence_level": 0.5,
                "reasoning": "LLM analysis unavailable - using fallback decision",
                "verification_status": "UNAVAILABLE - LLM analysis failed"
            },
            "prevention_recommendations": {
                "immediate_actions": ["Manual review required", "Continue monitoring"],
                "prevention_strategies": ["enhanced_monitoring", "manual_analysis"],
                "long_term_measures": ["System maintenance", "Model retraining"],
                "early_detection_tips": ["Monitor system health", "Check model availability"]
            },
            "decision_summary": {
                "final_action": "investigate",
                "priority_level": "MEDIUM",
                "requires_human_review": True,
                "automated_response": False
            },
            "analysis_metadata": {
                "processing_timestamp": datetime.now().isoformat(),
                "model_versions": {"status": "fallback_mode"}
            }
        }
    
    def _print_llm_summary(self, decisions: List[Dict[str, Any]]):
        """Print LLM analysis summary"""
        print(f"\n📊 TinyLlama Analysis Summary:")
        
        # Count actions
        actions = [d['llm_analysis']['recommended_action'] for d in decisions]
        action_counts = {action: actions.count(action) for action in set(actions)}
        
        # Count threat levels
        threat_levels = [d['llm_analysis']['threat_assessment'] for d in decisions]
        threat_counts = {level: threat_levels.count(level) for level in set(threat_levels)}
        
        # Count agreements
        agreements = [d['ml_verification']['llm_agrees_with_ml'] for d in decisions if d['ml_verification']['llm_agrees_with_ml'] is not None]
        agreement_rate = sum(agreements) / len(agreements) if agreements else 0
        
        print(f"   Recommended Actions:")
        for action, count in action_counts.items():
            print(f"     {action}: {count} ({count/len(decisions)*100:.1f}%)")
        
        print(f"   Threat Levels:")
        for level, count in threat_counts.items():
            print(f"     {level}: {count} ({count/len(decisions)*100:.1f}%)")
        
        print(f"   ML-LLM Agreement Rate: {agreement_rate*100:.1f}%")
        
        human_review_needed = sum(1 for d in decisions if d['decision_summary']['requires_human_review'])
        print(f"   Human Review Required: {human_review_needed} ({human_review_needed/len(decisions)*100:.1f}%)")
    
    def save_results(self, dataset_path: str, json_data: List[Dict[str, Any]], 
                    llm_decisions: List[Dict[str, Any]]) -> str:
        """Stage 6: Save all results"""
        self.print_stage_header(6, "RESULTS SAVING", "Saving all analysis results and generating final report")
        
        try:
            # Create output directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
            output_dir = f"final_test_results_{dataset_name}_{timestamp}"
            os.makedirs(output_dir, exist_ok=True)
            
            print(f"📁 Output directory: {output_dir}")
            
            # Save JSON data (ML results)
            json_file = f"{output_dir}/ml_analysis_json.json"
            with open(json_file, 'w') as f:
                json.dump(json_data, f, indent=2)
            print(f"💾 Saved ML analysis JSON: {json_file}")
            
            # Save LLM decisions
            decisions_file = f"{output_dir}/llm_decisions_complete.json"
            with open(decisions_file, 'w') as f:
                json.dump(llm_decisions, f, indent=2)
            print(f"💾 Saved LLM decisions: {decisions_file}")
            
            # Generate final summary report
            summary_report = self._generate_final_report(dataset_path, json_data, llm_decisions)
            summary_file = f"{output_dir}/final_summary_report.json"
            with open(summary_file, 'w') as f:
                json.dump(summary_report, f, indent=2)
            print(f"💾 Saved summary report: {summary_file}")
            
            # Generate human-readable report
            readable_report = self._generate_readable_report(summary_report, llm_decisions)
            readable_file = f"{output_dir}/analysis_report.txt"
            with open(readable_file, 'w') as f:
                f.write(readable_report)
            print(f"📄 Saved readable report: {readable_file}")
            
            print(f"✅ All results saved successfully to {output_dir}")
            return output_dir
            
        except Exception as e:
            print(f"❌ Failed to save results: {e}")
            raise
    
    def _generate_final_report(self, dataset_path: str, json_data: List[Dict[str, Any]], 
                              llm_decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate comprehensive final report"""
        
        # Basic statistics
        total_events = len(json_data)
        
        # ML statistics
        ml_classifications = [item['ml_analysis_results']['random_forest']['classification'] for item in json_data]
        ml_label_counts = {label: ml_classifications.count(label) for label in set(ml_classifications)}
        
        avg_ml_confidence = np.mean([item['ml_analysis_results']['random_forest']['confidence_score'] for item in json_data])
        avg_anomaly_score = np.mean([item['ml_analysis_results']['autoencoder']['anomaly_score'] for item in json_data])
        
        # LLM statistics
        llm_actions = [decision['llm_analysis']['recommended_action'] for decision in llm_decisions]
        action_counts = {action: llm_actions.count(action) for action in set(llm_actions)}
        
        threat_levels = [decision['llm_analysis']['threat_assessment'] for decision in llm_decisions]
        threat_counts = {level: threat_levels.count(level) for level in set(threat_levels)}
        
        avg_llm_confidence = np.mean([decision['llm_analysis']['confidence_level'] for decision in llm_decisions])
        
        # Agreement analysis
        agreements = [d['ml_verification']['llm_agrees_with_ml'] for d in llm_decisions if d['ml_verification']['llm_agrees_with_ml'] is not None]
        agreement_rate = sum(agreements) / len(agreements) if agreements else 0
        
        # Priority analysis
        priorities = [decision['decision_summary']['priority_level'] for decision in llm_decisions]
        priority_counts = {priority: priorities.count(priority) for priority in set(priorities)}
        
        human_review_count = sum(1 for d in llm_decisions if d['decision_summary']['requires_human_review'])
        automated_count = sum(1 for d in llm_decisions if d['decision_summary']['automated_response'])
        
        return {
            "analysis_metadata": {
                "dataset_source": dataset_path,
                "analysis_timestamp": datetime.now().isoformat(),
                "total_events_processed": total_events,
                "models_used": {
                    "ml_models": ["Random Forest", "Autoencoder"],
                    "llm_model": self.llm_agent.model_name
                }
            },
            "ml_model_performance": {
                "classification_distribution": ml_label_counts,
                "average_confidence": round(avg_ml_confidence, 3),
                "average_anomaly_score": round(avg_anomaly_score, 3),
                "anomalies_detected": sum(1 for item in json_data if item['ml_analysis_results']['autoencoder']['is_anomalous'])
            },
            "llm_analysis_results": {
                "action_distribution": action_counts,
                "threat_level_distribution": threat_counts,
                "average_confidence": round(avg_llm_confidence, 3),
                "ml_llm_agreement_rate": round(agreement_rate * 100, 1)
            },
            "decision_making_summary": {
                "priority_distribution": priority_counts,
                "human_review_required": human_review_count,
                "automated_responses": automated_count,
                "manual_review_rate": round((human_review_count / total_events) * 100, 1)
            },
            "prevention_analysis": {
                "top_prevention_strategies": self._get_top_prevention_strategies(llm_decisions),
                "common_immediate_actions": self._get_common_immediate_actions(llm_decisions),
                "risk_mitigation_coverage": self._assess_risk_coverage(llm_decisions)
            },
            "system_performance": {
                "processing_efficiency": "Completed successfully",
                "model_availability": {
                    "ml_models": "Available",
                    "llm_model": self.llm_agent.mode
                },
                "recommendations": self._get_system_recommendations(agreement_rate, avg_llm_confidence)
            }
        }
    
    def _get_top_prevention_strategies(self, decisions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Get most common prevention strategies"""
        all_strategies = []
        for decision in decisions:
            all_strategies.extend(decision['prevention_recommendations']['prevention_strategies'])
        
        strategy_counts = {strategy: all_strategies.count(strategy) for strategy in set(all_strategies)}
        top_strategies = sorted(strategy_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        
        return [{"strategy": strategy, "frequency": count} for strategy, count in top_strategies]
    
    def _get_common_immediate_actions(self, decisions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Get most common immediate actions"""
        all_actions = []
        for decision in decisions:
            all_actions.extend(decision['prevention_recommendations']['immediate_actions'])
        
        action_counts = {action: all_actions.count(action) for action in set(all_actions)}
        top_actions = sorted(action_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        
        return [{"action": action, "frequency": count} for action, count in top_actions]
    
    def _assess_risk_coverage(self, decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Assess risk mitigation coverage"""
        high_risk_events = sum(1 for d in decisions if d['decision_summary']['priority_level'] in ['HIGH', 'CRITICAL'])
        total_events = len(decisions)
        
        automated_coverage = sum(1 for d in decisions if d['decision_summary']['automated_response'])
        
        return {
            "high_risk_event_percentage": round((high_risk_events / total_events) * 100, 1) if total_events > 0 else 0,
            "automated_response_coverage": round((automated_coverage / total_events) * 100, 1) if total_events > 0 else 0,
            "manual_review_coverage": round(((total_events - automated_coverage) / total_events) * 100, 1) if total_events > 0 else 0
        }
    
    def _get_system_recommendations(self, agreement_rate: float, avg_confidence: float) -> List[str]:
        """Get system improvement recommendations"""
        recommendations = []
        
        if agreement_rate < 0.7:
            recommendations.append("Consider retraining ML models or adjusting LLM parameters for better agreement")
        
        if avg_confidence < 0.7:
            recommendations.append("Improve LLM confidence through better prompt engineering or model fine-tuning")
        
        if agreement_rate > 0.9 and avg_confidence > 0.8:
            recommendations.append("System performing excellently - consider deployment to production")
        
        recommendations.extend([
            "Regular model performance monitoring recommended",
            "Periodic retraining with new threat data",
            "Consider ensemble methods for improved accuracy"
        ])
        
        return recommendations
    
    def _generate_readable_report(self, summary: Dict[str, Any], decisions: List[Dict[str, Any]]) -> str:
        """Generate human-readable analysis report"""
        
        report = f"""
{'='*80}
MIL SHIELD - FINAL MODEL LLM TEST ANALYSIS REPORT
{'='*80}

ANALYSIS OVERVIEW
-----------------
Dataset: {summary['analysis_metadata']['dataset_source']}
Analysis Date: {summary['analysis_metadata']['analysis_timestamp']}
Total Events Processed: {summary['analysis_metadata']['total_events_processed']}
Models Used: {', '.join(summary['analysis_metadata']['models_used']['ml_models']) + ', ' + summary['analysis_metadata']['models_used']['llm_model']}

MACHINE LEARNING PERFORMANCE
-----------------------------
Classification Results:
"""
        
        for label, count in summary['ml_model_performance']['classification_distribution'].items():
            percentage = (count / summary['analysis_metadata']['total_events_processed']) * 100
            report += f"  {label}: {count} events ({percentage:.1f}%)\n"
        
        report += f"""
Average ML Confidence: {summary['ml_model_performance']['average_confidence']}
Average Anomaly Score: {summary['ml_model_performance']['average_anomaly_score']}
Anomalies Detected: {summary['ml_model_performance']['anomalies_detected']}

TINYLLAMA ANALYSIS RESULTS
---------------------------
Recommended Actions:
"""
        
        for action, count in summary['llm_analysis_results']['action_distribution'].items():
            percentage = (count / summary['analysis_metadata']['total_events_processed']) * 100
            report += f"  {action}: {count} events ({percentage:.1f}%)\n"
        
        report += f"""
Threat Level Assessment:
"""
        for level, count in summary['llm_analysis_results']['threat_level_distribution'].items():
            percentage = (count / summary['analysis_metadata']['total_events_processed']) * 100
            report += f"  {level}: {count} events ({percentage:.1f}%)\n"
        
        report += f"""
Average LLM Confidence: {summary['llm_analysis_results']['average_confidence']}
ML-LLM Agreement Rate: {summary['llm_analysis_results']['ml_llm_agreement_rate']}%

DECISION MAKING SUMMARY
-----------------------
Priority Distribution:
"""
        for priority, count in summary['decision_making_summary']['priority_distribution'].items():
            percentage = (count / summary['analysis_metadata']['total_events_processed']) * 100
            report += f"  {priority}: {count} events ({percentage:.1f}%)\n"
        
        report += f"""
Human Review Required: {summary['decision_making_summary']['human_review_required']} events ({summary['decision_making_summary']['manual_review_rate']}%)
Automated Responses: {summary['decision_making_summary']['automated_responses']} events

PREVENTION ANALYSIS
-------------------
Top Prevention Strategies:
"""
        for strategy in summary['prevention_analysis']['top_prevention_strategies']:
            report += f"  {strategy['strategy']}: {strategy['frequency']} times\n"
        
        report += f"""
Common Immediate Actions:
"""
        for action in summary['prevention_analysis']['common_immediate_actions']:
            report += f"  {action['action']}: {action['frequency']} times\n"
        
        report += f"""
Risk Coverage:
  High-Risk Events: {summary['prevention_analysis']['risk_mitigation_coverage']['high_risk_event_percentage']}%
  Automated Coverage: {summary['prevention_analysis']['risk_mitigation_coverage']['automated_response_coverage']}%
  Manual Review Coverage: {summary['prevention_analysis']['risk_mitigation_coverage']['manual_review_coverage']}%

SYSTEM RECOMMENDATIONS
----------------------
"""
        for rec in summary['system_performance']['recommendations']:
            report += f"• {rec}\n"
        
        report += f"""

SAMPLE DECISIONS
----------------
"""
        # Add sample decisions for reference
        for i, decision in enumerate(decisions[:3]):
            report += f"""
Event {i+1}: {decision['event_id']}
  ML Classification: {decision['ml_verification']['ml_classification']} (confidence: {decision['ml_verification']['ml_confidence']})
  LLM Assessment: {decision['llm_analysis']['threat_assessment']}
  Recommended Action: {decision['llm_analysis']['recommended_action']}
  ML-LLM Agreement: {decision['ml_verification']['llm_agrees_with_ml']}
  Human Review Needed: {decision['decision_summary']['requires_human_review']}
"""
        
        report += f"""
{'='*80}
Report generated by MIL SHIELD Final Model LLM Test
{'='*80}
"""
        
        return report
    
    def run_complete_test(self, dataset_path: str, max_events: int = None) -> str:
        """Run the complete testing pipeline"""
        
        print("🛡️  MIL SHIELD - FINAL MODEL LLM TEST")
        print("🔬 Complete Pipeline: Dataset → ML Models → JSON → TinyLlama → Decisions")
        print("=" * 80)
        
        try:
            # Stage 1: Load Dataset
            df = self.load_dataset(dataset_path, max_events)
            
            # Stage 2: Prepare ML Features
            features = self.prepare_ml_features(df)
            
            # Stage 3: Run ML Analysis
            ml_results = self.run_ml_analysis(features)
            
            # Stage 4: Create JSON for LLM
            json_data = self.create_json_for_llm(df, ml_results)
            
            # Stage 5: LLM Analysis and Decisions
            llm_decisions = self.llm_analysis_and_decisions(json_data)
            
            # Stage 6: Save Results
            output_dir = self.save_results(dataset_path, json_data, llm_decisions)
            
            # Final Summary
            self.print_stage_header(7, "COMPLETION", "Final test completed successfully")
            print(f"🎉 Analysis completed successfully!")
            print(f"📁 All results saved to: {output_dir}")
            print(f"📊 Processed {len(df)} events through complete pipeline")
            print(f"🤖 Models used: Random Forest, Autoencoder, {self.llm_agent.model_name}")
            print(f"⚡ TinyLlama provided verification, decisions, and prevention recommendations")
            
            return output_dir
            
        except Exception as e:
            print(f"\n❌ Complete test failed: {e}")
            logger.error(f"Complete test failed: {e}", exc_info=True)
            raise

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Final Model LLM Test for MIL SHIELD")
    parser.add_argument("--dataset", type=str, required=True, help="Path to dataset file (CSV/JSON/Excel)")
    parser.add_argument("--max-events", type=int, help="Maximum events to process")
    parser.add_argument("--output", type=str, help="Output directory name")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.dataset):
        print(f"❌ Dataset file not found: {args.dataset}")
        return
    
    try:
        # Initialize tester
        tester = FinalModelLLMTester()
        
        # Run complete test
        output_dir = tester.run_complete_test(args.dataset, args.max_events)
        
        print(f"\n✅ Test completed successfully!")
        print(f"📂 Results available in: {output_dir}")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")

if __name__ == "__main__":
    main()