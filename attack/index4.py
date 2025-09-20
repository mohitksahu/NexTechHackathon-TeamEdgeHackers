import pandas as pd
import os
import sys
import cv2
import numpy as np
import requests
import threading
import time
import random
import hashlib
import struct
import json
import csv
import pandas as pd
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QGridLayout, QFormLayout, QSplitter, QGroupBox, QLabel, 
    QPushButton, QLineEdit, QTextEdit, QTabWidget, QDoubleSpinBox,
    QMessageBox
)
from PyQt5.QtCore import QThread, pyqtSignal as Signal, QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QTextCursor, QCloseEvent
from urllib.parse import urlparse

class NetworkDataCollector:
    """Advanced network data collector for ML model training"""
    
    def __init__(self):
        self.capturing = False
        self.data_points = []
        self.start_time = None
        self.capture_interval = 0.5  # Capture every 500ms for high resolution data
        self.feature_names = [
            # Timestamp
            'timestamp', 'relative_time_seconds',
            
            # Network Metrics
            'latency_ms', 'packet_loss_percent', 'bandwidth_mbps', 
            'jitter_ms', 'throughput_kbps', 'connection_stability',
            
            # Security Metrics
            'frame_integrity_score', 'encryption_strength', 
            'injection_attempts', 'anomaly_score', 'malicious_patterns',
            'data_corruption_percent', 'checksum_valid',
            
            # Attack Indicators
            'ddos_intensity', 'mitm_active', 'injection_rate',
            'recon_probes', 'suspicious_traffic', 'failed_auth_attempts',
            
            # Attack Labels (for supervised learning)
            'attack_ddos', 'attack_mitm', 'attack_injection', 'attack_recon',
            'total_active_attacks', 'max_attack_intensity',
            
            # Derived Features
            'network_health_score', 'security_risk_level', 'stability_trend',
            'attack_severity', 'data_integrity_risk'
        ]
        
    def start_capture(self):
        """Start data collection"""
        self.capturing = True
        self.data_points = []
        self.start_time = time.time()
        print(f"Network data capture started at {datetime.now()}")
        
    def stop_capture(self):
        """Stop data collection"""
        self.capturing = False
        end_time = datetime.now()
        duration = len(self.data_points) * self.capture_interval
        print(f"Network data capture stopped at {end_time}")
        print(f"Collected {len(self.data_points)} data points over {duration:.1f} seconds")
        
    def collect_data_point(self, attack_simulator, base_metrics):
        """Collect a single data point with all features"""
        if not self.capturing or self.start_time is None:
            return
            
        current_time = time.time()
        relative_time = current_time - self.start_time
        
        # Get current metrics
        metrics = attack_simulator.get_current_metrics()
        network = metrics['network']
        security = metrics['security']
        attacks = metrics['attacks']
        active_attacks = metrics['active_attacks']
        intensities = metrics['intensities']
        
        # Calculate derived features
        network_health = self._calculate_network_health(network)
        security_risk = self._calculate_security_risk(security, attacks)
        stability_trend = self._calculate_stability_trend(network)
        attack_severity = self._calculate_attack_severity(active_attacks, intensities)
        data_integrity_risk = self._calculate_data_integrity_risk(security)
        
        # Create data point
        data_point = {
            # Timestamp
            'timestamp': datetime.fromtimestamp(current_time).isoformat(),
            'relative_time_seconds': relative_time,
            
            # Network Metrics
            'latency_ms': network['latency_ms'],
            'packet_loss_percent': network['packet_loss_percent'],
            'bandwidth_mbps': network['bandwidth_mbps'],
            'jitter_ms': network['jitter_ms'],
            'throughput_kbps': network['throughput_kbps'],
            'connection_stability': network['connection_stability'],
            
            # Security Metrics
            'frame_integrity_score': security['frame_integrity_score'],
            'encryption_strength': security['encryption_strength'],
            'injection_attempts': security['injection_attempts'],
            'anomaly_score': security['anomaly_score'],
            'malicious_patterns': security['malicious_patterns'],
            'data_corruption_percent': security['data_corruption_percent'],
            'checksum_valid': 1 if security['checksum_validation'] == 'VALID' else 0,
            
            # Attack Indicators
            'ddos_intensity': attacks['ddos_intensity'],
            'mitm_active': 1 if attacks['mitm_active'] else 0,
            'injection_rate': attacks['injection_rate'],
            'recon_probes': attacks['recon_probes'],
            'suspicious_traffic': attacks['suspicious_traffic'],
            'failed_auth_attempts': attacks['failed_auth_attempts'],
            
            # Attack Labels (Binary classification for each attack type)
            'attack_ddos': 1 if 'ddos' in active_attacks else 0,
            'attack_mitm': 1 if 'mitm' in active_attacks else 0,
            'attack_injection': 1 if 'injection' in active_attacks else 0,
            'attack_recon': 1 if 'reconnaissance' in active_attacks else 0,
            'total_active_attacks': len(active_attacks),
            'max_attack_intensity': max(intensities.values()) if intensities else 0,
            
            # Derived Features
            'network_health_score': network_health,
            'security_risk_level': security_risk,
            'stability_trend': stability_trend,
            'attack_severity': attack_severity,
            'data_integrity_risk': data_integrity_risk
        }
        
        self.data_points.append(data_point)
        
    def _calculate_network_health(self, network):
        """Calculate overall network health score (0-100)"""
        latency_score = max(0, 100 - (network['latency_ms'] - 20) / 2)  # Baseline 20ms
        packet_loss_score = max(0, 100 - network['packet_loss_percent'] * 5)
        bandwidth_score = min(100, network['bandwidth_mbps'] * 4)  # 25 Mbps = 100
        stability_score = network['connection_stability']
        
        return (latency_score + packet_loss_score + bandwidth_score + stability_score) / 4
        
    def _calculate_security_risk(self, security, attacks):
        """Calculate security risk level (0-100, higher = more risk)"""
        integrity_risk = 100 - security['frame_integrity_score']
        anomaly_risk = security['anomaly_score'] * 100
        corruption_risk = security['data_corruption_percent'] * 10
        pattern_risk = min(100, security['malicious_patterns'] * 2)
        
        return (integrity_risk + anomaly_risk + corruption_risk + pattern_risk) / 4
        
    def _calculate_stability_trend(self, network):
        """Calculate network stability trend"""
        if len(self.data_points) < 5:
            return 0
            
        recent_stability = [dp['connection_stability'] for dp in self.data_points[-5:]]
        trend = (recent_stability[-1] - recent_stability[0]) / len(recent_stability)
        return trend
        
    def _calculate_attack_severity(self, active_attacks, intensities):
        """Calculate overall attack severity (0-100)"""
        if not active_attacks:
            return 0
            
        severity_weights = {
            'ddos': 0.8,
            'mitm': 1.0,
            'injection': 0.9,
            'reconnaissance': 0.6
        }
        
        total_severity = 0
        for attack in active_attacks:
            intensity = intensities.get(attack, 0)
            weight = severity_weights.get(attack, 0.7)
            total_severity += intensity * weight * 100
            
        return min(100, total_severity / len(active_attacks))
        
    def _calculate_data_integrity_risk(self, security):
        """Calculate data integrity risk score (0-100)"""
        integrity_loss = 100 - security['frame_integrity_score']
        corruption_factor = security['data_corruption_percent'] * 10
        injection_risk = min(100, security['injection_attempts'] * 0.1)
        
        return (integrity_loss + corruption_factor + injection_risk) / 3
        
    def get_summary_statistics(self):
        """Get summary statistics of collected data"""
        if not self.data_points:
            return {}
            
        df = pd.DataFrame(self.data_points)
        
        summary = {
            'total_points': len(self.data_points),
            'duration_seconds': self.data_points[-1]['relative_time_seconds'],
            'attack_distribution': {
                'ddos_samples': df['attack_ddos'].sum(),
                'mitm_samples': df['attack_mitm'].sum(),
                'injection_samples': df['attack_injection'].sum(),
                'recon_samples': df['attack_recon'].sum(),
                'normal_samples': len(df[df['total_active_attacks'] == 0])
            },
            'network_metrics': {
                'avg_latency': df['latency_ms'].mean(),
                'max_latency': df['latency_ms'].max(),
                'avg_packet_loss': df['packet_loss_percent'].mean(),
                'max_packet_loss': df['packet_loss_percent'].max(),
                'min_bandwidth': df['bandwidth_mbps'].min(),
                'avg_bandwidth': df['bandwidth_mbps'].mean()
            },
            'security_metrics': {
                'min_integrity_score': df['frame_integrity_score'].min(),
                'avg_integrity_score': df['frame_integrity_score'].mean(),
                'max_anomaly_score': df['anomaly_score'].max(),
                'avg_anomaly_score': df['anomaly_score'].mean(),
                'total_injection_attempts': df['injection_attempts'].sum()
            }
        }
        
        return summary
        
    def export_to_csv(self, filename):
        """Export data to CSV format for PyTorch training"""
        if not self.data_points:
            return False
            
        df = pd.DataFrame(self.data_points)
        df.to_csv(filename, index=False)
        return True
        
    def export_to_json(self, filename):
        """Export data to JSON format"""
        if not self.data_points:
            return False
            
        export_data = {
            'metadata': {
                'capture_start': self.data_points[0]['timestamp'],
                'capture_end': self.data_points[-1]['timestamp'],
                'total_points': len(self.data_points),
                'feature_names': self.feature_names,
                'capture_interval_seconds': self.capture_interval
            },
            'summary_statistics': self.get_summary_statistics(),
            'data_points': self.data_points
        }
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2)
        return True
        
    def export_pytorch_tensors(self, base_filename):
        """Export data in PyTorch-ready format"""
        if not self.data_points:
            return False
            
        df = pd.DataFrame(self.data_points)
        
        # Feature columns (exclude timestamp and labels)
        feature_cols = [col for col in df.columns if not col.startswith(('timestamp', 'attack_'))]
        
        # Features (X)
        X = df[feature_cols].values.astype(np.float32)
        
        # Labels (y) - Multi-label classification
        label_cols = ['attack_ddos', 'attack_mitm', 'attack_injection', 'attack_recon']
        y = df[label_cols].values.astype(np.float32)
        
        # Save as numpy arrays (can be easily loaded in PyTorch)
        np.save(f"{base_filename}_features.npy", X)
        np.save(f"{base_filename}_labels.npy", y)
        
        # Save feature names
        with open(f"{base_filename}_feature_names.json", 'w') as f:
            json.dump({
                'feature_columns': feature_cols,
                'label_columns': label_cols,
                'data_shape': {
                    'features': X.shape,
                    'labels': y.shape
                }
            }, f, indent=2)
        
        return True

class CyberSecurityMetrics:
    """Track cybersecurity and network metrics"""
    
    def __init__(self):
        self.reset_metrics()
        
    def reset_metrics(self):
        self.network_metrics = {
            'latency_ms': 20,
            'packet_loss_percent': 0.1,
            'bandwidth_mbps': 25.0,
            'jitter_ms': 2,
            'throughput_kbps': 500,
            'connection_stability': 99.5
        }
        
        self.security_metrics = {
            'frame_integrity_score': 100.0,
            'authentication_status': 'AUTHENTICATED',
            'encryption_strength': 256,
            'checksum_validation': 'VALID',
            'injection_attempts': 0,
            'anomaly_score': 0.05,
            'malicious_patterns': 0,
            'data_corruption_percent': 0.0
        }
        
        self.attack_indicators = {
            'ddos_intensity': 0,
            'mitm_active': False,
            'injection_rate': 0,
            'recon_probes': 0,
            'suspicious_traffic': 0,
            'failed_auth_attempts': 0
        }

class RealisticAttackSimulator:
    """Realistic cybersecurity attack simulator"""
    
    def __init__(self):
        self.active_attacks = set()
        self.metrics = CyberSecurityMetrics()
        self.attack_start_times = {}
        self.attack_intensities = {}
        
        # Attack simulation functions
        self.attack_functions = {
            'ddos': self.simulate_ddos_attack,
            'mitm': self.simulate_mitm_attack,
            'injection': self.simulate_injection_attack,
            'reconnaissance': self.simulate_reconnaissance_attack
        }
        
        # Visual effect functions
        self.visual_effects = {
            'ddos': self.apply_ddos_visual_effects,
            'mitm': self.apply_mitm_visual_effects,
            'injection': self.apply_injection_visual_effects,
            'reconnaissance': self.apply_recon_visual_effects
        }
        
        # Camera shake and effect parameters
        self.shake_offset_x = 0
        self.shake_offset_y = 0
        self.flash_timer = 0
        self.glitch_timer = 0
    
    def add_attack(self, attack_type):
        if attack_type not in self.active_attacks:
            self.active_attacks.add(attack_type)
            self.attack_start_times[attack_type] = time.time()
            self.attack_intensities[attack_type] = 0.1
            
    def remove_attack(self, attack_type):
        self.active_attacks.discard(attack_type)
        if attack_type in self.attack_start_times:
            del self.attack_start_times[attack_type]
        if attack_type in self.attack_intensities:
            del self.attack_intensities[attack_type]
            
    def clear_attacks(self):
        self.active_attacks.clear()
        self.attack_start_times.clear()
        self.attack_intensities.clear()
        self.metrics.reset_metrics()
    
    def update_attack_metrics(self):
        """Update all attack metrics - called every 2 seconds"""
        # Reset to baseline if no attacks
        if not self.active_attacks:
            self.metrics.reset_metrics()
            return
        
        # Update each active attack
        for attack_type in self.active_attacks:
            if attack_type in self.attack_functions:
                self.attack_functions[attack_type]()
                
        return self.get_current_metrics()
    
    def simulate_ddos_attack(self):
        """Simulate Distributed Denial of Service Attack"""
        duration = time.time() - self.attack_start_times.get('ddos', time.time())
        
        # Increase intensity over time
        intensity = min(1.0, duration / 30.0)  # Ramp up over 30 seconds
        self.attack_intensities['ddos'] = intensity
        
        # Network degradation
        self.metrics.network_metrics['latency_ms'] = 20 + (intensity * 200)  # 20ms -> 220ms
        self.metrics.network_metrics['packet_loss_percent'] = 0.1 + (intensity * 15)  # 0.1% -> 15.1%
        self.metrics.network_metrics['bandwidth_mbps'] = 25.0 * (1 - intensity * 0.8)  # 25Mbps -> 5Mbps
        self.metrics.network_metrics['jitter_ms'] = 2 + (intensity * 50)  # 2ms -> 52ms
        self.metrics.network_metrics['throughput_kbps'] = 500 * (1 - intensity * 0.7)  # 500kbps -> 150kbps
        self.metrics.network_metrics['connection_stability'] = 99.5 - (intensity * 30)  # 99.5% -> 69.5%
        
        # Security indicators
        self.metrics.attack_indicators['ddos_intensity'] = intensity * 100
        self.metrics.attack_indicators['suspicious_traffic'] += random.randint(50, 200)
        self.metrics.security_metrics['anomaly_score'] = 0.05 + (intensity * 0.4)  # 0.05 -> 0.45
        
        # Frame corruption due to network issues
        self.metrics.security_metrics['frame_integrity_score'] = 100 - (intensity * 40)  # 100 -> 60
        self.metrics.security_metrics['data_corruption_percent'] = intensity * 8  # 0% -> 8%
    
    def simulate_mitm_attack(self):
        """Simulate Man-in-the-Middle Attack"""
        duration = time.time() - self.attack_start_times.get('mitm', time.time())
        intensity = min(1.0, duration / 20.0)  # Ramp up over 20 seconds
        self.attack_intensities['mitm'] = intensity
        
        # Authentication and encryption compromise
        if intensity > 0.3:
            self.metrics.security_metrics['authentication_status'] = 'COMPROMISED'
            self.metrics.security_metrics['encryption_strength'] = 256 - (intensity * 200)  # 256 -> 56 bit
            
        if intensity > 0.6:
            self.metrics.security_metrics['checksum_validation'] = 'INVALID'
            
        # Data interception indicators
        self.metrics.attack_indicators['mitm_active'] = True
        self.metrics.attack_indicators['failed_auth_attempts'] += random.randint(1, 5)
        
        # Frame manipulation
        self.metrics.security_metrics['frame_integrity_score'] = 100 - (intensity * 30)  # 100 -> 70
        self.metrics.security_metrics['malicious_patterns'] += random.randint(1, 3)
        self.metrics.security_metrics['anomaly_score'] = 0.05 + (intensity * 0.35)  # 0.05 -> 0.4
        
        # Network latency increase due to proxy routing
        self.metrics.network_metrics['latency_ms'] = 20 + (intensity * 80)  # 20ms -> 100ms
        
    def simulate_injection_attack(self):
        """Simulate Frame/Code Injection Attack"""
        duration = time.time() - self.attack_start_times.get('injection', time.time())
        intensity = min(1.0, duration / 15.0)  # Ramp up over 15 seconds
        self.attack_intensities['injection'] = intensity
        
        # Injection rate increases
        injection_rate = intensity * 50  # 0 -> 50 injections per second
        self.attack_intensities['injection'] = injection_rate
        self.metrics.attack_indicators['injection_rate'] = injection_rate
        
        # Security compromise
        self.metrics.security_metrics['injection_attempts'] += random.randint(5, 20)
        self.metrics.security_metrics['frame_integrity_score'] = 100 - (intensity * 50)  # 100 -> 50
        self.metrics.security_metrics['malicious_patterns'] += random.randint(2, 8)
        self.metrics.security_metrics['data_corruption_percent'] = intensity * 12  # 0% -> 12%
        
        # Buffer overflow simulation
        if intensity > 0.5:
            self.metrics.security_metrics['checksum_validation'] = 'BUFFER_OVERFLOW_DETECTED'
            
        # Anomaly detection triggers
        self.metrics.security_metrics['anomaly_score'] = 0.05 + (intensity * 0.6)  # 0.05 -> 0.65
        
        # Network impact from malicious payload
        self.metrics.network_metrics['bandwidth_mbps'] = 25.0 - (intensity * 10)  # 25Mbps -> 15Mbps
        
    def simulate_reconnaissance_attack(self):
        """Simulate Network Reconnaissance Attack"""
        duration = time.time() - self.attack_start_times.get('reconnaissance', time.time())
        intensity = min(1.0, duration / 25.0)  # Ramp up over 25 seconds
        self.attack_intensities['reconnaissance'] = intensity
        
        # Scanning activity
        probe_rate = intensity * 100  # 0 -> 100 probes per second
        self.metrics.attack_indicators['recon_probes'] += random.randint(10, 50)
        
        # Network fingerprinting
        self.metrics.attack_indicators['suspicious_traffic'] += random.randint(20, 100)
        self.metrics.security_metrics['failed_auth_attempts'] += random.randint(1, 10)
        
        # Bandwidth consumption from scanning
        self.metrics.network_metrics['bandwidth_mbps'] = 25.0 - (intensity * 5)  # 25Mbps -> 20Mbps
        self.metrics.network_metrics['latency_ms'] = 20 + (intensity * 30)  # 20ms -> 50ms
        
        # Security alerts
        self.metrics.security_metrics['anomaly_score'] = 0.05 + (intensity * 0.25)  # 0.05 -> 0.3
        
        # Port scan detection
        if intensity > 0.4:
            self.metrics.security_metrics['malicious_patterns'] += random.randint(5, 15)
    
    def apply_visual_effects(self, frame):
        """Apply all active attack visual effects"""
        if not self.active_attacks:
            # Add a blue tint to indicate 'secure' mode
            overlay = frame.copy()
            blue_overlay = np.zeros_like(frame)
            blue_overlay[:, :, 0] = 120
            frame = cv2.addWeighted(frame, 0.85, blue_overlay, 0.15, 0)
            return frame
        
        modified_frame = frame.copy()
        total_intensity = sum(self.attack_intensities.values())
        # Apply individual attack effects
        for attack_type in self.active_attacks:
            if attack_type in self.visual_effects:
                modified_frame = self.visual_effects[attack_type](modified_frame)
        # Always add a strong red tint and distortion when any attack is active
        red_overlay = np.zeros_like(modified_frame)
        red_overlay[:, :, 2] = 120 + int(80 * min(1, total_intensity))
        modified_frame = cv2.addWeighted(modified_frame, 0.7, red_overlay, 0.3, 0)
        # Add a swirl distortion for dramatic effect
        if total_intensity > 0.2:
            h, w = modified_frame.shape[:2]
            center = (w // 2, h // 2)
            strength = int(2 + 8 * min(1, total_intensity))
            radius = int(min(w, h) // 2)
            
            # Create a simple distortion effect using coordinate transformation
            y_indices, x_indices = np.ogrid[:h, :w]
            x_centered = x_indices - center[0]
            y_centered = y_indices - center[1]
            
            # Create radial distance and angle maps
            r = np.sqrt(x_centered**2 + y_centered**2)
            theta = np.arctan2(y_centered, x_centered)
            
            # Apply swirl transformation within radius
            mask = r <= radius
            swirl_amount = strength * 0.01 * (1 - r[mask] / radius)
            theta_new = theta.copy()
            theta_new[mask] += swirl_amount
            
            # Convert back to cartesian coordinates
            x_new = r * np.cos(theta_new) + center[0]
            y_new = r * np.sin(theta_new) + center[1]
            
            # Clip coordinates to image bounds
            x_new = np.clip(x_new, 0, w-1).astype(np.int32)
            y_new = np.clip(y_new, 0, h-1).astype(np.int32)
            
            # Apply the distortion
            distorted_frame = modified_frame.copy()
            distorted_frame[y_indices, x_indices] = modified_frame[y_new, x_new]
            modified_frame = distorted_frame
        # Emergency alert overlays for critical situations
        if total_intensity > 0.6:
            modified_frame = self.apply_emergency_alerts(modified_frame, total_intensity)
        self.flash_timer += 1
        self.glitch_timer += 1
        return modified_frame
    
    def apply_camera_shake(self, frame, intensity):
        """Apply camera shake effect based on attack intensity"""
        if intensity == 0:
            return frame
            
        h, w = frame.shape[:2]
        
        # Calculate shake amount based on intensity
        max_shake = int(min(20, intensity * 15))
        
        # Generate random shake offset
        self.shake_offset_x = random.randint(-max_shake, max_shake)
        self.shake_offset_y = random.randint(-max_shake, max_shake)
        
        # Create transformation matrix for translation
        translation_matrix = np.array([[1.0, 0.0, float(self.shake_offset_x)], 
                                     [0.0, 1.0, float(self.shake_offset_y)]], dtype=np.float32)
        
        # Apply shake transformation
        shaken_frame = cv2.warpAffine(frame, translation_matrix, (w, h))
        
        return shaken_frame
    
    def apply_screen_flash(self, frame, intensity):
        """Apply warning screen flash effect"""
        # Flash red every few frames based on intensity
        flash_frequency = max(3, int(10 - intensity * 8))
        
        if self.flash_timer % flash_frequency == 0:
            # Create red overlay
            red_overlay = np.zeros_like(frame)
            red_overlay[:, :, 2] = int(255 * min(0.8, intensity))  # Red channel
            
            # Blend with original frame
            alpha = 0.3 + (intensity * 0.4)  # Intensity affects flash opacity
            flashed_frame = cv2.addWeighted(frame, 1-alpha, red_overlay, alpha, 0)
            return flashed_frame
        
        return frame
    
    def apply_glitch_effects(self, frame, intensity):
        """Apply digital glitch effects for severe attacks"""
        h, w = frame.shape[:2]
        glitched_frame = frame.copy()
        
        # Digital noise lines
        if self.glitch_timer % 5 == 0:
            num_lines = int(intensity * 10)
            for _ in range(num_lines):
                y = random.randint(0, h-1)
                # Create horizontal noise line
                noise_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                cv2.line(glitched_frame, (0, y), (w, y), noise_color, random.randint(1, 3))
        
        # Chromatic aberration effect
        if intensity > 0.8:
            # Split RGB channels and offset them slightly
            b, g, r = cv2.split(glitched_frame)
            
            # Create slight offset for red and blue channels
            offset = int(intensity * 5)
            
            # Shift red channel
            red_shifted = np.zeros_like(r)
            if offset < w:
                red_shifted[:, offset:] = r[:, :-offset]
            
            # Shift blue channel opposite direction
            blue_shifted = np.zeros_like(b)
            if offset < w:
                blue_shifted[:, :-offset] = b[:, offset:]
            
            # Recombine channels
            glitched_frame = cv2.merge([blue_shifted, g, red_shifted])
        
        # Data corruption blocks
        if random.random() < intensity * 0.3:
            block_size = random.randint(10, 50)
            x = random.randint(0, max(1, w - block_size))
            y = random.randint(0, max(1, h - block_size))
            
            # Fill block with random color or invert colors
            if random.random() > 0.5:
                glitched_frame[y:y+block_size, x:x+block_size] = random.randint(0, 255)
            else:
                # Invert colors in the block
                block = glitched_frame[y:y+block_size, x:x+block_size].astype(np.int16)
                inverted_block = 255 - block
                glitched_frame[y:y+block_size, x:x+block_size] = np.clip(inverted_block, 0, 255).astype(np.uint8)
        
        return glitched_frame
    
    def apply_emergency_alerts(self, frame, total_intensity):
        """Apply emergency alert overlays for critical security situations"""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        
        # Determine threat level based on intensity
        if total_intensity > 0.9:
            threat_level = "CRITICAL"
            threat_color = (0, 0, 255)  # Red
        elif total_intensity > 0.75:
            threat_level = "HIGH"
            threat_color = (0, 100, 255)  # Orange
        else:
            threat_level = "ELEVATED"
            threat_color = (0, 255, 255)  # Yellow
        
        # Blinking alert banner
        blink_rate = max(2, int(8 - total_intensity * 6))
        if self.flash_timer % blink_rate < blink_rate // 2:
            # Top banner
            cv2.rectangle(overlay, (0, 0), (w, 80), threat_color, -1)
            cv2.putText(overlay, f"SECURITY BREACH - {threat_level} THREAT", 
                       (w//2 - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(overlay, f"MULTIPLE ATTACKS DETECTED", 
                       (w//2 - 150, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Side warning indicators
        if total_intensity > 0.7:
            # Left side warning strip
            cv2.rectangle(overlay, (0, 0), (10, h), threat_color, -1)
            # Right side warning strip  
            cv2.rectangle(overlay, (w-10, 0), (w, h), threat_color, -1)
        
        # Bottom status bar
        if total_intensity > 0.8:
            status_height = 60
            cv2.rectangle(overlay, (0, h-status_height), (w, h), (0, 0, 0), -1)
            
            # Attack type indicators
            x_offset = 10
            for attack_type in self.active_attacks:
                attack_intensity = self.attack_intensities.get(attack_type, 0)
                status_text = f"{attack_type.upper()}: {attack_intensity*100:.0f}%"
                cv2.putText(overlay, status_text, (x_offset, h-35), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, threat_color, 1)
                x_offset += 150
            
            # Emergency response instructions
            cv2.putText(overlay, "INITIATING COUNTERMEASURES", (10, h-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Critical situation - full screen warning
        if total_intensity > 0.95:
            # Semi-transparent red overlay
            red_overlay = np.zeros_like(frame)
            red_overlay[:, :] = [0, 0, 255]
            overlay = cv2.addWeighted(overlay, 0.7, red_overlay, 0.3, 0)
            
            # Large warning text
            cv2.putText(overlay, "SYSTEM UNDER ATTACK", (w//2 - 180, h//2 - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(overlay, "DISCONNECT IMMEDIATELY", (w//2 - 170, h//2 + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Blend overlay with original frame
        alpha = 0.8
        alerted_frame = cv2.addWeighted(frame, alpha, overlay, 1-alpha, 0)
        
        return alerted_frame
    
    def apply_border_effects(self, frame, total_intensity):
        """Apply border effects to indicate attack intensity"""
        h, w = frame.shape[:2]
        bordered_frame = frame.copy()
        
        # Calculate border thickness based on intensity
        border_thickness = int(total_intensity * 12)
        
        # Color coding based on intensity
        if total_intensity > 0.8:
            border_color = (0, 0, 255)  # Red for critical
        elif total_intensity > 0.6:
            border_color = (0, 140, 255)  # Orange for high
        else:
            border_color = (0, 255, 255)  # Yellow for elevated
        
        # Pulsing border effect
        pulse_rate = max(3, int(10 - total_intensity * 6))
        if self.flash_timer % pulse_rate < pulse_rate // 2:
            # Draw border
            cv2.rectangle(bordered_frame, (0, 0), (w-1, h-1), border_color, border_thickness)
            
            # Corner indicators for severe attacks
            if total_intensity > 0.7:
                corner_size = 30
                # Top-left corner
                cv2.rectangle(bordered_frame, (0, 0), (corner_size, corner_size), border_color, -1)
                # Top-right corner
                cv2.rectangle(bordered_frame, (w-corner_size, 0), (w, corner_size), border_color, -1)
                # Bottom-left corner
                cv2.rectangle(bordered_frame, (0, h-corner_size), (corner_size, h), border_color, -1)
                # Bottom-right corner
                cv2.rectangle(bordered_frame, (w-corner_size, h-corner_size), (w, h), border_color, -1)
        
        return bordered_frame
    
    def apply_ddos_visual_effects(self, frame):
        """Visual effects for DDoS attack - network degradation"""
        intensity = self.attack_intensities.get('ddos', 0)
        
        # Frame drops simulation (black frames intermittently)
        if random.random() < intensity * 0.3:
            return np.zeros_like(frame)
        
        # Compression artifacts
        noise = np.random.randint(0, int(50 * intensity), frame.shape, dtype=np.uint8)
        noisy_frame = cv2.add(frame, noise)
        
        # Blur due to packet loss
        blur_amount = int(3 + intensity * 5)
        blurred = cv2.blur(noisy_frame, (blur_amount, blur_amount))
        
        # Digital signal degradation - pixelation effect
        if intensity > 0.4:
            h, w = blurred.shape[:2]
            pixel_size = int(5 + intensity * 10)
            
            # Downscale and upscale to create pixelation
            small = cv2.resize(blurred, (w // pixel_size, h // pixel_size), interpolation=cv2.INTER_LINEAR)
            pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            blurred = pixelated
        
        # Bandwidth throttling - horizontal scan lines
        if intensity > 0.3:
            h, w = blurred.shape[:2]
            for i in range(0, h, int(8 - intensity * 4)):
                cv2.line(blurred, (0, i), (w, i), (0, 0, 0), 1)
        
        # Network error overlay
        if intensity > 0.5:
            cv2.putText(blurred, "NETWORK CONGESTION", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(blurred, f"PACKET LOSS: {intensity*100:.0f}%", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Critical threshold - severe degradation
        if intensity > 0.8:
            # Complete signal breakdown
            h, w = blurred.shape[:2]
            num_dead_blocks = int(intensity * 20)
            for _ in range(num_dead_blocks):
                x1, y1 = random.randint(0, w-50), random.randint(0, h-50)
                x2, y2 = x1 + 40, y1 + 40
                blurred[y1:y2, x1:x2] = 0  # Dead signal blocks
        
        return blurred
    
    def apply_mitm_visual_effects(self, frame):
        """Visual effects for MITM attack - data manipulation"""
        intensity = self.attack_intensities.get('mitm', 0)
        
        # Color channel manipulation (data interception)
        modified = frame.copy()
        
        # Hue shift (encrypted data being decrypted/re-encrypted)
        hsv = cv2.cvtColor(modified, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0] + int(30 * intensity)) % 180
        modified = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # Data tampering - color channel separation
        if intensity > 0.4:
            h, w = modified.shape[:2]
            # Split frame into sections with different color manipulations
            section_height = h // 4
            
            # Red channel enhancement (simulating data modification)
            modified[0:section_height, :, 2] = np.minimum(255, modified[0:section_height, :, 2] * (1 + intensity))
            
            # Green channel suppression
            modified[section_height:2*section_height, :, 1] = modified[section_height:2*section_height, :, 1] * (1 - intensity*0.5)
        
        # Man-in-the-middle visual overlay
        if intensity > 0.3:
            cv2.putText(modified, "AUTHENTICATION COMPROMISED", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(modified, "DATA INTERCEPTION DETECTED", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Checksum error simulation with visual corruption
        if intensity > 0.6:
            # Random pixel corruption in blocks
            h, w = modified.shape[:2]
            num_corrupt_blocks = int(intensity * 15)
            for _ in range(num_corrupt_blocks):
                x1, y1 = random.randint(0, w-20), random.randint(0, h-20)
                x2, y2 = x1 + 15, y1 + 15
                # Create checksum error pattern
                modified[y1:y2, x1:x2] = [0, 0, 255]  # Red corruption blocks
        
        # Certificate tampering visualization
        if intensity > 0.7:
            # Add "INVALID CERTIFICATE" watermark
            h, w = modified.shape[:2]
            
            # Create semi-transparent overlay
            overlay = modified.copy()
            cv2.putText(overlay, "CERTIFICATE INVALID", (w//4, h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            cv2.addWeighted(modified, 0.7, overlay, 0.3, 0, modified)
        
        return modified
    
    def apply_injection_visual_effects(self, frame):
        """Visual effects for injection attack - malicious code injection"""
        intensity = self.attack_intensities.get('injection', 0)
        
        modified = frame.copy()
        h, w = frame.shape[:2]
        
        # Buffer overflow visualization - expanding scanlines
        scanline_density = max(1, int(8 - intensity * 6))
        for i in range(0, h, scanline_density):
            color_intensity = int(255 * intensity)
            # Create RGB scanlines with different intensities
            line_color = (0, color_intensity, color_intensity) if i % 2 == 0 else (color_intensity, 0, color_intensity)
            cv2.line(modified, (0, i), (w, i), line_color, 1)
        
        # Memory corruption blocks
        if intensity > 0.3:
            num_blocks = int(intensity * 12)
            for _ in range(num_blocks):
                block_size = random.randint(15, 40)
                x = random.randint(0, max(1, w - block_size))
                y = random.randint(0, max(1, h - block_size))
                
                # Create memory corruption pattern
                corruption_color = (random.randint(0, 255), 0, random.randint(100, 255))
                cv2.rectangle(modified, (x, y), (x + block_size, y + block_size), corruption_color, -1)
        
        # Stack overflow simulation - vertical lines growing
        if intensity > 0.5:
            num_stacks = int(intensity * 8)
            for i in range(num_stacks):
                x = random.randint(0, w-1)
                stack_height = int(h * intensity * random.random())
                cv2.line(modified, (x, h), (x, h - stack_height), (255, 0, 0), 2)
        
        # Injection payload overlay
        if intensity > 0.4:
            cv2.putText(modified, "MALICIOUS CODE DETECTED", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(modified, "BUFFER OVERFLOW ATTEMPT", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        # Binary code overlay (simulating injected code)
        if intensity > 0.6:
            binary_text = ''.join(random.choices('01', k=50))
            cv2.putText(modified, binary_text, (10, h-40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            
            # Add more binary streams
            for i in range(int(intensity * 5)):
                y_pos = h - 60 - (i * 20)
                if y_pos > 80:
                    binary_stream = ''.join(random.choices('01 ', k=60))
                    cv2.putText(modified, binary_stream, (10, y_pos), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 100, 0), 1)
        
        # Critical injection - complete system compromise simulation
        if intensity > 0.8:
            # Add red warning border
            border_thickness = int(intensity * 8)
            cv2.rectangle(modified, (0, 0), (w-1, h-1), (0, 0, 255), border_thickness)
            
            # System compromised overlay
            cv2.putText(modified, "SYSTEM COMPROMISED", (w//4, h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        
        return modified
    
    def apply_recon_visual_effects(self, frame):
        """Visual effects for reconnaissance attack - network scanning"""
        intensity = self.attack_intensities.get('reconnaissance', 0)
        
        modified = frame.copy()
        h, w = frame.shape[:2]
        
        # Grid overlay (network scanning pattern)
        grid_size = int(50 - intensity * 20)  # Denser grid = more intensive scan
        overlay = frame.copy()
        
        for i in range(0, w, grid_size):
            cv2.line(overlay, (i, 0), (i, h), (255, 255, 0), 1)
        for i in range(0, h, grid_size):
            cv2.line(overlay, (0, i), (w, i), (255, 255, 0), 1)
        
        modified = cv2.addWeighted(modified, 0.8, overlay, 0.2, 0)
        
        # Radar sweep effect
        if intensity > 0.3:
            center_x, center_y = w // 2, h // 2
            radar_radius = int(min(w, h) * intensity * 0.4)
            
            # Rotating sweep line
            angle = (time.time() * 60 * intensity) % 360
            end_x = int(center_x + radar_radius * np.cos(np.radians(angle)))
            end_y = int(center_y + radar_radius * np.sin(np.radians(angle)))
            
            cv2.line(modified, (center_x, center_y), (end_x, end_y), (0, 255, 255), 2)
            cv2.circle(modified, (center_x, center_y), radar_radius, (0, 255, 255), 1)
        
        # Port scanning visualization
        if intensity > 0.4:
            # Animated scanning lines
            scan_offset = int(time.time() * 50 * intensity) % w
            for i in range(3):
                x_pos = (scan_offset + i * w // 3) % w
                cv2.line(modified, (x_pos, 0), (x_pos, h), (255, 255, 0), 2)
        
        # Scanning indicator
        if intensity > 0.3:
            cv2.putText(modified, f"PORT SCAN DETECTED", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(modified, f"SCAN INTENSITY: {intensity*100:.0f}%", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Target acquisition boxes
        if intensity > 0.5:
            num_boxes = int(intensity * 10)
            for _ in range(num_boxes):
                x1, y1 = random.randint(0, w-100), random.randint(0, h-50)
                x2, y2 = x1 + 80, y1 + 40
                cv2.rectangle(modified, (x1, y1), (x2, y2), (255, 255, 0), 1)
                
                # Add target lock indicators
                if intensity > 0.7:
                    cv2.circle(modified, (x1 + 40, y1 + 20), 15, (255, 0, 0), 2)
                    cv2.putText(modified, "LOCK", (x1 + 25, y1 + 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
        
        # Network topology mapping
        if intensity > 0.6:
            # Draw network nodes and connections
            num_nodes = int(intensity * 8)
            nodes = [(random.randint(50, w-50), random.randint(50, h-50)) for _ in range(num_nodes)]
            
            # Draw connections between nodes
            for i in range(len(nodes)):
                for j in range(i+1, min(i+3, len(nodes))):
                    cv2.line(modified, nodes[i], nodes[j], (0, 255, 0), 1)
            
            # Draw nodes
            for node in nodes:
                cv2.circle(modified, node, 5, (0, 255, 0), -1)
        
        # Advanced persistent threat visualization
        if intensity > 0.8:
            cv2.putText(modified, "APT DETECTED - ADVANCED SCANNING", (10, h-40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            
            # Add warning border
            cv2.rectangle(modified, (0, 0), (w-1, h-1), (255, 255, 0), 3)
        
        return modified
    
    def get_current_metrics(self):
        """Get current attack metrics for logging"""
        return {
            'network': self.metrics.network_metrics.copy(),
            'security': self.metrics.security_metrics.copy(),
            'attacks': self.metrics.attack_indicators.copy(),
            'active_attacks': list(self.active_attacks),
            'intensities': self.attack_intensities.copy()
        }

class CameraStreamWorker(QThread):
    """Worker thread for handling camera stream"""
    frameReady = Signal(np.ndarray)
    connectionLost = Signal()
    metricsUpdated = Signal(dict)
    
    def __init__(self):
        super().__init__()
        self.stream_url = ""
        self.running = False
        self.cap = None
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.current_fps = 0
        self.http_stream_mode = False
        
    def set_stream_url(self, url):
        self.stream_url = url
        
    def run(self):
        """Main streaming loop"""
        self.running = True
        self.connect_to_stream()
        
        while self.running:
            if self.http_stream_mode:
                self.handle_http_stream()
            elif self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    self.frameReady.emit(frame)
                    self.calculate_fps()
                else:
                    self.connectionLost.emit()
                    break
            else:
                time.sleep(1)
                if self.running:
                    self.connect_to_stream()
    
    def handle_http_stream(self):
        """Handle HTTP MJPEG streaming"""
        try:
            response = requests.get(self.stream_url, stream=True, timeout=10)
            
            if response.status_code == 200:
                bytes_data = bytes()
                for chunk in response.iter_content(chunk_size=1024):
                    if not self.running:
                        break
                        
                    bytes_data += chunk
                    
                    # Look for JPEG boundaries
                    start = bytes_data.find(b'\xff\xd8')  # JPEG start
                    end = bytes_data.find(b'\xff\xd9')    # JPEG end
                    
                    if start != -1 and end != -1:
                        # Extract JPEG image
                        jpg = bytes_data[start:end+2]
                        bytes_data = bytes_data[end+2:]
                        
                        # Convert to OpenCV frame
                        img_array = np.frombuffer(jpg, dtype=np.uint8)
                        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        
                        if frame is not None:
                            self.frameReady.emit(frame)
                            self.calculate_fps()
            else:
                time.sleep(1)
                
        except Exception as e:
            print(f"HTTP stream error: {e}")
            time.sleep(1)
    
    def connect_to_stream(self):
        """Try to connect to camera stream"""
        if not self.stream_url:
            return
            
        print(f"Attempting to connect to: {self.stream_url}")
        
        try:
            # First try as OpenCV VideoCapture for MJPEG streams
            self.cap = cv2.VideoCapture(self.stream_url)
            if self.cap.isOpened():
                # Test if we can read a frame
                ret, frame = self.cap.read()
                if ret:
                    print(f"Successfully connected via OpenCV")
                    self.http_stream_mode = False
                    return
                else:
                    self.cap.release()
            
            # Try as HTTP MJPEG stream
            print("Trying HTTP MJPEG mode...")
            self.http_stream_mode = True
            self.cap = None
            
        except Exception as e:
            print(f"Failed to connect: {str(e)}")
    
    def calculate_fps(self):
        """Calculate current FPS"""
        self.fps_counter += 1
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.last_fps_time = current_time
            
            # Emit metrics
            metrics = {
                'fps': self.current_fps,
                'resolution': '640x480',
                'data_rate': random.randint(150, 250),
                'latency': random.randint(20, 70)
            }
            self.metricsUpdated.emit(metrics)
    
    def stop(self):
        """Stop the stream"""
        self.running = False
        if self.cap:
            self.cap.release()

class LogWidget(QTextEdit):
    """Enhanced log widget with color coding"""
    
    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setStyleSheet("""
            QTextEdit {
                background-color: #0d1117;
                color: #c9d1d9;
                border: 1px solid #30363d;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 10px;
            }
        """)
        
    def log(self, level, category, message):
        """Add log entry with enhanced formatting"""
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]  # Include milliseconds
        
        colors = {
            'INFO': '#58a6ff',
            'WARNING': '#f0cc00', 
            'ERROR': '#f85149',
            'ATTACK': '#ff7b72',
            'SECURITY': '#ff6b9d',
            'NETWORK': '#7c3aed',
            'METRICS': '#10b981',
            'DATA': '#f79000'
        }
        
        color = colors.get(level, '#c9d1d9')
        
        formatted_message = f"""
        <span style="color: #7d8590; font-size: 9px">{timestamp}</span>
        <span style="color: {color}; font-weight: bold">[{level}]</span>
        <span style="color: {color}; font-weight: bold">[{category}]</span>
        <span style="color: #c9d1d9; font-size: 10px">{message}</span>
        """
        
        self.append(formatted_message)
        self.moveCursor(QTextCursor.MoveOperation.End)

class CameraCybersecurityPlatform(QMainWindow):
    def update_data_statistics(self):
        """Update the statistics display with current collected data."""
        summary = self.data_collector.get_summary_statistics()
        if not summary:
            self.data_stats.setText("No data collected")
            return
        total_points = summary['total_points']
        duration = summary['duration_seconds']
        attack_dist = summary['attack_distribution']
        stats_text = f"""Total Samples: {total_points}\nDuration: {duration:.1f}s\nRate: {total_points/max(duration, 1):.1f} samples/sec\n\nAttack Distribution:\nNormal: {attack_dist['normal_samples']}\nDDoS: {attack_dist['ddos_samples']}\nMITM: {attack_dist['mitm_samples']}\nInjection: {attack_dist['injection_samples']}\nRecon: {attack_dist['recon_samples']}\n\nReady for ML training"""
        self.data_stats.setText(stats_text)
    def collect_data_point(self):
        """Collect a data point for ML training if capturing is active."""
        if self.data_collector.capturing:
            self.data_collector.collect_data_point(self.attack_simulator, self.base_metrics)
    def export_attack_data(self, attack_type):
        """Extract and export rows from CICIDS2017_sample.csv where label matches attack_type."""
        import pandas as pd
        import os
        # Use only the attached CICIDS2017_sample.csv file
        dataset_path = os.path.join(os.path.dirname(__file__), "data", "CICIDS2017_sample.csv")
        output_path = os.path.join(os.path.dirname(__file__), f"{attack_type.lower()}_attack_data.csv")
        if not os.path.exists(dataset_path):
            self.log('ERROR', 'Export', f"Dataset file {dataset_path} not found.")
            return False
        try:
            df = pd.read_csv(dataset_path)
            if 'label' not in df.columns:
                self.log('ERROR', 'Export', "Dataset does not contain 'label' column.")
                return False
            filtered = df[df['label'].str.lower().str.contains(attack_type.lower())]
            filtered.to_csv(output_path, index=False)
            self.log('INFO', 'Export', f"Exported {len(filtered)} rows for attack '{attack_type}' to {output_path}")
            return True
        except Exception as e:
            self.log('ERROR', 'Export', f"Failed to export attack data: {e}")
            return False
    """Enhanced main application with realistic attack simulation and ML data collection"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Advanced Camera Cybersecurity Attack Simulation Platform v3.1 - ML Edition")
        self.setGeometry(100, 100, 1800, 1100)
        
        # Initialize components
        self.stream_worker = CameraStreamWorker()
        self.attack_simulator = RealisticAttackSimulator()
        self.data_collector = NetworkDataCollector()
        
        # Stream data
        self.current_frame = None
        self.base_metrics = {'fps': 0, 'resolution': '0x0', 'data_rate': 0, 'latency': 0}
        self.is_connected = False
        
        # Setup UI
        self.setup_ui()
        self.setup_connections()
        self.setup_timers()
        
        # Apply dark theme
        self.apply_dark_theme()
        
    def setup_ui(self):
        """Setup the user interface"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        
        # Header section
        header_layout = self.create_header()
        main_layout.addLayout(header_layout)
        
        # Content section
        content_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Video section
        video_widget = self.create_video_section()
        content_splitter.addWidget(video_widget)
        
        # Controls section
        controls_widget = self.create_controls_section()
        content_splitter.addWidget(controls_widget)
        
        # ML Data Collection section
        ml_widget = self.create_ml_data_section()
        content_splitter.addWidget(ml_widget)
        
        content_splitter.setSizes([1000, 400, 350])
        main_layout.addWidget(content_splitter)
        
        # Terminal section
        terminal_widget = self.create_terminal_section()
        main_layout.addWidget(terminal_widget)
        
        # Set layout ratios
        main_layout.setStretch(1, 1)
        main_layout.setStretch(2, 0)
    
    def create_header(self):
        """Create header with connection controls"""
        layout = QHBoxLayout()
        
        # Connection controls
        layout.addWidget(QLabel("Camera Stream Endpoint:"))
        
        self.url_input = QLineEdit("http://localhost:5000/video_feed")
        self.url_input.setMinimumWidth(300)
        layout.addWidget(self.url_input)
        
        self.connect_btn = QPushButton("Connect to Camera")
        self.connect_btn.clicked.connect(self.connect_to_camera)
        layout.addWidget(self.connect_btn)
        
        layout.addStretch()
        
        # Status indicators
        self.connection_status = QLabel("Disconnected")
        self.connection_status.setStyleSheet("color: #f85149; font-weight: bold;")
        layout.addWidget(self.connection_status)
        
        # Data collection status
        self.data_collection_status = QLabel("Data Collection: OFF")
        self.data_collection_status.setStyleSheet("color: #7d8590; font-weight: bold;")
        layout.addWidget(self.data_collection_status)
        
        self.emergency_btn = QPushButton("Emergency Stop")
        self.emergency_btn.setStyleSheet("background-color: #da3633; color: white; font-weight: bold;")
        self.emergency_btn.clicked.connect(self.emergency_stop)
        layout.addWidget(self.emergency_btn)
        
        return layout
    
    def create_video_section(self):
        """Create video display section"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Video displays
        video_layout = QHBoxLayout()
        
        # Original feed
        original_group = QGroupBox("Original Camera Feed")
        original_layout = QVBoxLayout(original_group)
        
        # Metrics for original
        self.original_metrics = QLabel("FPS: 0 | Resolution: 0x0 | Status: Disconnected")
        original_layout.addWidget(self.original_metrics)
        
        self.original_display = QLabel()
        self.original_display.setMinimumSize(640, 480)
        self.original_display.setStyleSheet("border: 2px solid #30363d; background-color: black;")
        self.original_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_display.setText("📹 Camera Not Connected\nConnect to localhost:5000 to view feed")
        original_layout.addWidget(self.original_display)
        
        video_layout.addWidget(original_group)
        
        # Monitored feed
        monitored_group = QGroupBox("Cybersecurity Analysis Feed")
        monitored_layout = QVBoxLayout(monitored_group)
        
        # Metrics for monitored
        self.monitored_metrics = QLabel("Threats: 0 | Anomaly Score: 0.05 | Status: SECURE")
        monitored_layout.addWidget(self.monitored_metrics)
        
        self.monitored_display = QLabel()
        self.monitored_display.setMinimumSize(640, 480)
        self.monitored_display.setStyleSheet("border: 2px solid #30363d; background-color: black;")
        self.monitored_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.monitored_display.setText("🛡️ Advanced Threat Analysis\nReal-time attack detection & simulation")
        monitored_layout.addWidget(self.monitored_display)
        
        video_layout.addWidget(monitored_group)
        
        layout.addLayout(video_layout)
        return widget
    
    def create_controls_section(self):
        """Create enhanced attack controls section"""
        widget = QWidget()
        widget.setMaximumWidth(380)
        layout = QVBoxLayout(widget)
        
        # Controls header
        header = QGroupBox("Realistic Cybersecurity Attack Simulation")
        header_layout = QVBoxLayout(header)
        
        subtitle = QLabel("Execute realistic attacks with real-world impact")
        subtitle.setStyleSheet("color: #7d8590; font-size: 11px;")
        header_layout.addWidget(subtitle)
        
        layout.addWidget(header)
        
        # Network & Security Status
        status_group = QGroupBox("System Status")
        status_layout = QVBoxLayout(status_group)
        
        self.network_status = QLabel("Network: NORMAL | Security: SECURE | Threats: 0")
        self.network_status.setStyleSheet("font-size: 10px;")
        status_layout.addWidget(self.network_status)
        
        layout.addWidget(status_group)
        
        # Attack buttons with detailed descriptions
        attacks_group = QGroupBox("Advanced Attack Vectors")
        attacks_layout = QGridLayout(attacks_group)
        
        self.attack_buttons = {}
        attacks = [
            ('ddos', 'DDoS Flood Attack', 'Network congestion, packet loss, latency spikes'),
            ('mitm', 'MITM Interception', 'Data manipulation, auth bypass, encryption break'),
            ('injection', 'Code Injection', 'Buffer overflow, payload insertion, frame corruption'),
            ('reconnaissance', 'Network Recon', 'Port scanning, fingerprinting, probe attacks')
        ]
        
        for i, (attack_id, name, desc) in enumerate(attacks):
            btn = QPushButton(f"{name}\n{desc}")
            btn.setCheckable(True)
            btn.setMinimumHeight(70)
            btn.clicked.connect(lambda checked, aid=attack_id: self.toggle_attack(aid, checked))
            self.attack_buttons[attack_id] = btn
            attacks_layout.addWidget(btn, i // 2, i % 2)
        
        layout.addWidget(attacks_group)
        
        # Real-time metrics display
        metrics_group = QGroupBox("Live Attack Metrics")
        metrics_layout = QVBoxLayout(metrics_group)
        
        self.attack_metrics_display = QLabel("No active attacks")
        self.attack_metrics_display.setStyleSheet("font-size: 9px; font-family: monospace;")
        self.attack_metrics_display.setWordWrap(True)
        metrics_layout.addWidget(self.attack_metrics_display)
        
        layout.addWidget(metrics_group)
        
        # Control actions
        actions_group = QGroupBox("Control Actions")
        actions_layout = QVBoxLayout(actions_group)
        
        screenshot_btn = QPushButton("Capture Evidence")
        screenshot_btn.clicked.connect(self.take_screenshot)
        actions_layout.addWidget(screenshot_btn)
        
        stop_attacks_btn = QPushButton("STOP ALL ATTACKS")
        stop_attacks_btn.setStyleSheet("background-color: #da3633; color: white; font-weight: bold;")
        stop_attacks_btn.clicked.connect(self.stop_all_attacks)
        actions_layout.addWidget(stop_attacks_btn)
        
        layout.addWidget(actions_group)
        
        layout.addStretch()
        return widget
    
    def create_ml_data_section(self):
        """Create ML data collection and export section"""
        widget = QWidget()
        widget.setMaximumWidth(350)
        layout = QVBoxLayout(widget)
        
        # ML Data Collection header
        header = QGroupBox("🤖 Machine Learning Data Collection")
        header_layout = QVBoxLayout(header)
        
        subtitle = QLabel("Collect network data for ML model training")
        subtitle.setStyleSheet("color: #7d8590; font-size: 11px;")
        header_layout.addWidget(subtitle)
        
        layout.addWidget(header)
        
        # Data collection controls
        collection_group = QGroupBox("Data Capture Controls")
        collection_layout = QVBoxLayout(collection_group)
        
        # Start/Stop buttons
        buttons_layout = QHBoxLayout()
        
        self.start_capture_btn = QPushButton("Start Data Capture")
        self.start_capture_btn.setStyleSheet("background-color: #238636; color: white; font-weight: bold;")
        self.start_capture_btn.clicked.connect(self.start_data_capture)
        buttons_layout.addWidget(self.start_capture_btn)
        
        self.stop_capture_btn = QPushButton("Stop Capture")
        self.stop_capture_btn.setStyleSheet("background-color: #da3633; color: white; font-weight: bold;")
        self.stop_capture_btn.clicked.connect(self.stop_data_capture)
        self.stop_capture_btn.setEnabled(False)
        buttons_layout.addWidget(self.stop_capture_btn)
        
        collection_layout.addLayout(buttons_layout)
        
        # Capture settings
        settings_layout = QFormLayout()
        
        self.capture_interval = QDoubleSpinBox()
        self.capture_interval.setRange(0.1, 5.0)
        self.capture_interval.setValue(0.5)
        self.capture_interval.setSuffix(" seconds")
        settings_layout.addRow("Capture Interval:", self.capture_interval)
        
        collection_layout.addLayout(settings_layout)
        
        layout.addWidget(collection_group)
        
        # Data statistics
        stats_group = QGroupBox("Collection Statistics")
        stats_layout = QVBoxLayout(stats_group)
        
        self.data_stats = QLabel("No data collected")
        self.data_stats.setStyleSheet("font-size: 10px; font-family: monospace;")
        self.data_stats.setWordWrap(True)
        stats_layout.addWidget(self.data_stats)
        
        layout.addWidget(stats_group)
        
        # Export controls
        export_group = QGroupBox("Export Training Data")
        export_layout = QVBoxLayout(export_group)
        
        export_csv_btn = QPushButton("Export CSV (Pandas)")
        export_csv_btn.clicked.connect(self.export_csv_data)
        export_layout.addWidget(export_csv_btn)
        
        export_json_btn = QPushButton("Export JSON (Detailed)")
        export_json_btn.clicked.connect(self.export_json_data)
        export_layout.addWidget(export_json_btn)
        
        export_pytorch_btn = QPushButton("Export PyTorch Ready")
        export_pytorch_btn.setStyleSheet("background-color: #fb8500; color: white; font-weight: bold;")
        export_pytorch_btn.clicked.connect(self.export_pytorch_data)
        export_layout.addWidget(export_pytorch_btn)
        
        # Clear data button
        clear_data_btn = QPushButton("Clear Collected Data")
        clear_data_btn.setStyleSheet("background-color: #6c757d; color: white;")
        clear_data_btn.clicked.connect(self.clear_collected_data)
        export_layout.addWidget(clear_data_btn)
        
        layout.addWidget(export_group)
        
        # Feature information
        features_group = QGroupBox("ML Features (35 total)")
        features_layout = QVBoxLayout(features_group)
        
        feature_info = QLabel("""Network: latency, packet_loss, bandwidth, jitter, throughput
Security: integrity_score, encryption, anomaly_score
Attacks: ddos_intensity, mitm_active, injection_rate, recon_probes  
Labels: attack_ddos, attack_mitm, attack_injection, attack_recon
Derived: network_health, security_risk, attack_severity""")
        feature_info.setStyleSheet("font-size: 8px; color: #7d8590;")
        feature_info.setWordWrap(True)
        features_layout.addWidget(feature_info)
        
        layout.addWidget(features_group)
        
        layout.addStretch()
        return widget
    
    def create_terminal_section(self):
        """Create enhanced terminal section"""
        widget = QWidget()
        widget.setMaximumHeight(280)
        layout = QHBoxLayout(widget)
        
        # Terminal tabs
        self.log_tabs = QTabWidget()
        self.log_tabs.setTabPosition(QTabWidget.TabPosition.West)
        
        # Create log widgets for different categories
        self.log_widgets = {}
        categories = ['Network Analysis', 'Security Events', 'Attack Metrics', 'ML Data Collection', 'System Health']
        
        for category in categories:
            log_widget = LogWidget()
            self.log_widgets[category] = log_widget
            self.log_tabs.addTab(log_widget, category)
        
        layout.addWidget(self.log_tabs)
        
        # Initialize with startup messages
        self.log('INFO', 'SYSTEM', 'Advanced Cybersecurity Platform v3.1 - ML Edition initialized')
        self.log('INFO', 'NETWORK', 'Baseline metrics established - awaiting camera connection')
        self.log('SECURITY', 'AUTH', 'Authentication system ready - all protocols active')
        self.log('INFO', 'SYSTEM', 'Real-time attack simulation engine loaded')
        self.log('DATA', 'ML', 'Machine Learning data collection system ready')
        self.log('DATA', 'ML', 'Features: 35 total (network, security, attack indicators, labels)')
        
        return widget
    
    def setup_connections(self):
        """Setup signal connections"""
        self.stream_worker.frameReady.connect(self.update_video_displays)
        self.stream_worker.connectionLost.connect(self.handle_connection_loss)
        self.stream_worker.metricsUpdated.connect(self.update_base_metrics)
    
    def setup_timers(self):
        """Setup update timers"""
        # UI update timer
        self.ui_timer = QTimer()
        self.ui_timer.timeout.connect(self.update_ui_metrics)
        self.ui_timer.start(1000)
        
        # Attack metrics update timer (every 2 seconds)
        self.attack_timer = QTimer()
        self.attack_timer.timeout.connect(self.update_attack_metrics)
        self.attack_timer.start(2000)
        
        # Data collection timer (configurable interval)
        self.data_collection_timer = QTimer()
        self.data_collection_timer.timeout.connect(self.collect_data_point)
        
    def apply_dark_theme(self):
        """Apply enhanced dark theme"""
        dark_stylesheet = """
        QMainWindow {
            background-color: #0d1117;
            color: #c9d1d9;
        }
        QWidget {
            background-color: #0d1117;
            color: #c9d1d9;
        }
        QGroupBox {
            font-weight: bold;
            border: 2px solid #30363d;
            border-radius: 6px;
            margin-top: 1ex;
            padding-top: 10px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px 0 5px;
        }
        QPushButton {
            background-color: #238636;
            border: 1px solid #30363d;
            color: #f0f6fc;
            padding: 8px 16px;
            border-radius: 6px;
            font-weight: bold;
        }
        QPushButton:hover {
            background-color: #2ea043;
        }
        QPushButton:checked {
            background-color: #da3633;
        }
        QLineEdit, QDoubleSpinBox {
            background-color: #21262d;
            border: 1px solid #30363d;
            color: #c9d1d9;
            padding: 8px 12px;
            border-radius: 6px;
        }
        QLabel {
            color: #c9d1d9;
        }
        QTabWidget::pane {
            border: 1px solid #30363d;
            background-color: #161b22;
        }
        QTabBar::tab {
            background-color: #21262d;
            color: #c9d1d9;
            padding: 8px 12px;
            border: 1px solid #30363d;
        }
        QTabBar::tab:selected {
            background-color: #0d1117;
            color: #58a6ff;
        }
        """
        self.setStyleSheet(dark_stylesheet)
    
    # Data Collection Methods
    def start_data_capture(self):
        """Start ML data collection"""
        if not self.is_connected:
            self.log('ERROR', 'ML_DATA', 'Cannot start data collection: Camera not connected')
            QMessageBox.warning(self, "Error", "Please connect to camera first")
            return
        
        # Update capture interval
        self.data_collector.capture_interval = self.capture_interval.value()
        
        # Start collection
        self.data_collector.start_capture()
        
        # Start timer with configured interval
        interval_ms = int(self.data_collector.capture_interval * 1000)
        self.data_collection_timer.start(interval_ms)
        
        # Update UI
        self.start_capture_btn.setEnabled(False)
        self.stop_capture_btn.setEnabled(True)
        self.capture_interval.setEnabled(False)
        
        self.data_collection_status.setText("Data Collection: ACTIVE")
        self.data_collection_status.setStyleSheet("color: #3fb950; font-weight: bold;")
        
        self.log('DATA', 'ML_START', f'Data collection started - interval: {self.data_collector.capture_interval}s')
        self.log('DATA', 'ML_START', 'Collecting 35 features per sample for attack classification training')
    
    def stop_data_capture(self):
        """Stop ML data collection"""
        self.data_collection_timer.stop()
        self.data_collector.stop_capture()
        # Automatically save main dataset for exporter
        import os
        main_dataset_path = os.path.join(os.path.dirname(__file__), "network_attack_data.csv")
        if self.data_collector.export_to_csv(main_dataset_path):
            self.log('DATA', 'EXPORT', f'Main dataset saved to {main_dataset_path}')
        else:
            self.log('ERROR', 'EXPORT', 'Failed to save main dataset for exporter')
        
        # Update UI
        self.start_capture_btn.setEnabled(True)
        self.stop_capture_btn.setEnabled(False)
        self
        
        self.data_collection_status.setText("Data Collection: STOPPED")
        self.data_collection_status.setStyleSheet("color: #f0cc00; font-weight: bold;")
        
        # Show summary
        summary = self.data_collector.get_summary_statistics()
        if not summary:
            self.data_stats.setText("No data collected")
            return
        
        total_points = len(self.data_collector.data_points)
        duration = self.data_collector.data_points[-1]['relative_time_seconds'] if self.data_collector.data_points else 0
        
        # Calculate attack distribution
        attack_counts = {
            'normal': 0, 'ddos': 0, 'mitm': 0, 'injection': 0, 'recon': 0
        }
        
        for dp in self.data_collector.data_points:
            if dp['total_active_attacks'] == 0:
                attack_counts['normal'] += 1
            if dp['attack_ddos']:
                attack_counts['ddos'] += 1
            if dp['attack_mitm']:
                attack_counts['mitm'] += 1
            if dp['attack_injection']:
                attack_counts['injection'] += 1
            if dp['attack_recon']:
                attack_counts['recon'] += 1
        
        stats_text = f"""Total Samples: {total_points}
Duration: {duration:.1f}s
Rate: {total_points/max(duration, 1):.1f} samples/sec

Attack Distribution:
Normal: {attack_counts['normal']}
DDoS: {attack_counts['ddos']}
MITM: {attack_counts['mitm']}
Injection: {attack_counts['injection']}
Recon: {attack_counts['recon']}

Ready for ML training"""
        
        self.data_stats.setText(stats_text)
    
    def export_csv_data(self):
        """Export collected data to CSV format"""
        if not self.data_collector.data_points:
            QMessageBox.warning(self, "No Data", "No data to export. Start data collection first.")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cybersec_training_data_{timestamp}.csv"
        
        if self.data_collector.export_to_csv(filename):
            summary = self.data_collector.get_summary_statistics()
            self.log('DATA', 'EXPORT', f'CSV export successful: {filename}')
            self.log('DATA', 'EXPORT', f'Exported {summary["total_points"]} samples with 35 features')
            QMessageBox.information(self, "Export Success", f"Data exported to {filename}")
        else:
            self.log('ERROR', 'EXPORT', 'CSV export failed')
            QMessageBox.critical(self, "Export Failed", "Failed to export CSV data")
    
    def export_json_data(self):
        """Export collected data to JSON format with metadata"""
        if not self.data_collector.data_points:
            QMessageBox.warning(self, "No Data", "No data to export. Start data collection first.")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cybersec_detailed_data_{timestamp}.json"
        
        if self.data_collector.export_to_json(filename):
            summary = self.data_collector.get_summary_statistics()
            self.log('DATA', 'EXPORT', f'JSON export successful: {filename}')
            self.log('DATA', 'EXPORT', f'Includes metadata, statistics, and {summary["total_points"]} samples')
            QMessageBox.information(self, "Export Success", f"Detailed data exported to {filename}")
        else:
            self.log('ERROR', 'EXPORT', 'JSON export failed')
            QMessageBox.critical(self, "Export Failed", "Failed to export JSON data")
    
    def export_pytorch_data(self):
        """Export data in PyTorch-ready format"""
        if not self.data_collector.data_points:
            QMessageBox.warning(self, "No Data", "No data to export. Start data collection first.")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = f"pytorch_training_data_{timestamp}"
        
        if self.data_collector.export_pytorch_tensors(base_filename):
            summary = self.data_collector.get_summary_statistics()
            self.log('DATA', 'PYTORCH', f'PyTorch export successful: {base_filename}_*')
            self.log('DATA', 'PYTORCH', f'Files: features.npy, labels.npy, feature_names.json')
            self.log('DATA', 'PYTORCH', f'Shape - Features: ({summary["total_points"]}, 30), Labels: ({summary["total_points"]}, 4)')
            self.log('DATA', 'PYTORCH', 'Ready for torch.from_numpy() loading in PyTorch')
            
            QMessageBox.information(self, "PyTorch Export Success", 
                                   f"PyTorch-ready files exported:\n"
                                   f"• {base_filename}_features.npy\n"
                                   f"• {base_filename}_labels.npy\n"
                                   f"• {base_filename}_feature_names.json")
        else:
            self.log('ERROR', 'PYTORCH', 'PyTorch export failed')
            QMessageBox.critical(self, "Export Failed", "Failed to export PyTorch data")
    
    def clear_collected_data(self):
        """Clear all collected data"""
        reply = QMessageBox.question(self, "Clear Data", 
                                   "Are you sure you want to clear all collected data?",
                                   QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No)
        
        if reply == QMessageBox.StandardButton.Yes:
            self.data_collector.data_points.clear()
            self.data_stats.setText("No data collected")
            self.log('DATA', 'CLEAR', 'All collected data cleared')
    
    def connect_to_camera(self):
        """Connect to camera stream"""
        url = self.url_input.text().strip()
        if not url:
            self.log('ERROR', 'CONNECTION', 'No endpoint specified')
            return
        
        self.log('INFO', 'CONNECTION', f'Establishing secure connection to: {url}')
        self.log('SECURITY', 'AUTH', 'Initiating authentication handshake...')
        self.connection_status.setText("Connecting...")
        self.connection_status.setStyleSheet("color: #f0cc00; font-weight: bold;")
        
        # Stop existing stream if running
        if self.stream_worker.isRunning():
            self.stream_worker.stop()
            self.stream_worker.wait()
        
        self.stream_worker.set_stream_url(url)
        self.stream_worker.start()
    
    def update_video_displays(self, frame):
        """Update both video displays"""
        if frame is None:
            return
        
        self.current_frame = frame.copy()
        self.is_connected = True
        
        # Update connection status
        if self.connection_status.text() not in ["Connected", "Under Attack"]:
            self.connection_status.setText("Connected")
            self.connection_status.setStyleSheet("color: #3fb950; font-weight: bold;")
            self.log('INFO', 'CONNECTION', 'Camera stream connected successfully')
            self.log('SECURITY', 'AUTH', 'Authentication successful - encrypted channel established')
            self.log('NETWORK', 'BASELINE', 'Network baseline established - monitoring commenced')
        
        # Original display
        original_pixmap = self.frame_to_pixmap(frame)
        self.original_display.setPixmap(original_pixmap)
        
        # Monitored display with attack effects
        monitored_frame = self.attack_simulator.apply_visual_effects(frame)
        monitored_pixmap = self.frame_to_pixmap(monitored_frame)
        self.monitored_display.setPixmap(monitored_pixmap)
    
    def frame_to_pixmap(self, frame):
        """Convert OpenCV frame to QPixmap"""
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        
        q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
        q_image = q_image.rgbSwapped()
        
        pixmap = QPixmap.fromImage(q_image)
        return pixmap.scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    
    def update_base_metrics(self, metrics):
        """Update base stream metrics"""
        self.base_metrics.update(metrics)
    
    def update_attack_metrics(self):
        """Update attack metrics every 2 seconds"""
        current_metrics = self.attack_simulator.update_attack_metrics()
        
        if not self.attack_simulator.active_attacks:
            return
        
        # Log detailed cybersecurity changes
        self.log_cybersecurity_changes(current_metrics)
        
        # Update metrics display
        self.update_metrics_display(current_metrics)
    
    def log_cybersecurity_changes(self, metrics):
        """Log detailed cybersecurity and network changes"""
        network = metrics['network']
        security = metrics['security']
        attacks = metrics['attacks']
        
        # Network impact logging
        if attacks['ddos_intensity'] > 0:
            self.log('NETWORK', 'DDOS', 
                    f"Latency: {network['latency_ms']:.1f}ms (+{network['latency_ms']-20:.1f}) | "
                    f"Packet Loss: {network['packet_loss_percent']:.2f}% | "
                    f"Bandwidth: {network['bandwidth_mbps']:.1f}Mbps")
            
        if attacks['mitm_active']:
            self.log('SECURITY', 'MITM', 
                    f"Auth Status: {security['authentication_status']} | "
                    f"Encryption: {security['encryption_strength']}bit | "
                    f"Checksum: {security['checksum_validation']}")
            
        if attacks['injection_rate'] > 0:
            self.log('SECURITY', 'INJECTION', 
                    f"Injection Rate: {attacks['injection_rate']:.1f}/sec | "
                    f"Integrity Score: {security['frame_integrity_score']:.1f}% | "
                    f"Malicious Patterns: {security['malicious_patterns']}")
            
        if attacks['recon_probes'] > 0:
            self.log('NETWORK', 'RECON', 
                    f"Probe Count: {attacks['recon_probes']} | "
                    f"Failed Auth: {attacks['failed_auth_attempts']} | "
                    f"Suspicious Traffic: {attacks['suspicious_traffic']}")
        
        # Overall security status
        anomaly_score = security['anomaly_score']
        if anomaly_score > 0.3:
            threat_level = "HIGH" if anomaly_score > 0.5 else "MEDIUM"
            self.log('SECURITY', 'THREAT', 
                    f"Anomaly Score: {anomaly_score:.3f} | Threat Level: {threat_level} | "
                    f"Data Corruption: {security['data_corruption_percent']:.1f}%")
    
    def update_metrics_display(self, metrics):
        """Update the metrics display widget"""
        network = metrics['network']
        security = metrics['security']
        attacks = metrics['attacks']
        
        display_text = f"""Network Status:
Latency: {network['latency_ms']:.1f}ms | Bandwidth: {network['bandwidth_mbps']:.1f}Mbps
Packet Loss: {network['packet_loss_percent']:.2f}% | Jitter: {network['jitter_ms']:.1f}ms

Security Status:
Anomaly Score: {security['anomaly_score']:.3f} | Integrity: {security['frame_integrity_score']:.1f}%
Auth: {security['authentication_status']} | Encryption: {security['encryption_strength']}bit

Attack Indicators:
DDoS Intensity: {attacks['ddos_intensity']:.1f}% | Injection Rate: {attacks['injection_rate']:.1f}/sec
Recon Probes: {attacks['recon_probes']} | MITM Active: {attacks['mitm_active']}"""
        
        self.attack_metrics_display.setText(display_text)
    
    def update_ui_metrics(self):
        """Update UI metric displays"""
        # Get current attack metrics
        current_metrics = self.attack_simulator.get_current_metrics()
        
        # Original feed metrics
        fps = self.base_metrics.get('fps', 0)
        resolution = self.base_metrics.get('resolution', '0x0')
        status = "Connected" if self.is_connected else "Disconnected"
        self.original_metrics.setText(f"FPS: {fps} | Resolution: {resolution} | Status: {status}")
        
        # Monitored feed metrics
        threat_count = len(self.attack_simulator.active_attacks)
        anomaly_score = current_metrics['security']['anomaly_score']
        
        if threat_count > 0:
            threat_level = "HIGH" if anomaly_score > 0.5 else "MEDIUM" if anomaly_score > 0.3 else "LOW"
            status_text = f"UNDER ATTACK ({threat_level})"
            status_color = "#f85149" if threat_level == "HIGH" else "#f0cc00"
        else:
            status_text = "SECURE"
            status_color = "#3fb950"
            
        self.monitored_metrics.setText(
            f"Threats: {threat_count} | Anomaly Score: {anomaly_score:.3f} | Status: {status_text}")
        
        # Network status
        if self.is_connected:
            network = current_metrics['network']
            security_status = "COMPROMISED" if threat_count > 0 else "SECURE"
            
            self.network_status.setText(
                f"Network: {network['latency_ms']:.0f}ms latency | "
                f"Security: {security_status} | Threats: {threat_count}")
        else:
            self.network_status.setText("Network: DISCONNECTED | Security: OFFLINE | Threats: 0")
        
        # Update connection status color based on attacks
        if self.is_connected:
            if threat_count > 0:
                self.connection_status.setText("Under Attack")
                self.connection_status.setStyleSheet("color: #f0cc00; font-weight: bold;")
            else:
                self.connection_status.setText("Connected")
                self.connection_status.setStyleSheet("color: #3fb950; font-weight: bold;")
        
        # Update data collection statistics if active
        if self.data_collector.capturing:
            self.update_data_statistics()
    
    def toggle_attack(self, attack_type, checked):
        """Toggle realistic attack simulation"""
        if not self.is_connected:
            self.log('ERROR', 'ATTACK', f'Cannot execute {attack_type.upper()}: Camera not connected')
            self.attack_buttons[attack_type].setChecked(False)
            return
        
        if checked:
            self.attack_simulator.add_attack(attack_type)
            self.log('ATTACK', 'INITIATED', 
                    f'🚨 {attack_type.upper()} ATTACK INITIATED - Monitoring impact on network and security layers')
            
            # Log data collection impact
            if self.data_collector.capturing:
                self.log('DATA', 'ML_ATTACK', f'{attack_type.upper()} attack data now being captured for ML training')
            
            # Log attack-specific initiation details
            if attack_type == 'ddos':
                self.log('NETWORK', 'DDOS', 'Flood attack commenced - expect network degradation, latency spikes')
            elif attack_type == 'mitm':
                self.log('SECURITY', 'MITM', 'Interception attack active - auth bypass attempts, data manipulation')
            elif attack_type == 'injection':
                self.log('SECURITY', 'INJECTION', 'Code injection started - buffer overflow simulation, payload insertion')
            elif attack_type == 'reconnaissance':
                self.log('NETWORK', 'RECON', 'Network scanning initiated - port probes, fingerprinting attempts')
                
        else:
            self.attack_simulator.remove_attack(attack_type)
            self.log('ATTACK', 'TERMINATED', f'{attack_type.upper()} attack terminated - systems recovering')
            
            if self.data_collector.capturing:
                self.log('DATA', 'ML_RECOVERY', f'{attack_type.upper()} recovery data being captured')
    
    def stop_all_attacks(self):
        """Emergency stop all attacks"""
        if self.attack_simulator.active_attacks:
            active_list = ', '.join(self.attack_simulator.active_attacks)
            self.log('ATTACK', 'EMERGENCY_STOP', f'🛑 EMERGENCY STOP: Terminating all attacks: {active_list}')
            self.log('SECURITY', 'RECOVERY', 'All attack vectors neutralized - initiating system recovery')
            
            if self.data_collector.capturing:
                self.log('DATA', 'ML_STOP_ATTACKS', 'Emergency stop - recovery data being captured for ML training')
            
        self.attack_simulator.clear_attacks()
        
        for button in self.attack_buttons.values():
            button.setChecked(False)
        
        if self.is_connected:
            self.connection_status.setText("Connected")
            self.connection_status.setStyleSheet("color: #3fb950; font-weight: bold;")
            
        self.log('NETWORK', 'RECOVERY', 'Network metrics returning to baseline - system secure')
    
    def take_screenshot(self):
        """Take forensic screenshot"""
        if self.current_frame is None:
            self.log('WARNING', 'FORENSICS', 'No video feed available for evidence capture')
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save original frame
        original_filename = f"evidence_original_{timestamp}.jpg"
        cv2.imwrite(original_filename, self.current_frame)
        
        # Save attack-modified frame
        attacked_frame = self.attack_simulator.apply_visual_effects(self.current_frame)
        attacked_filename = f"evidence_attacked_{timestamp}.jpg"
        cv2.imwrite(attacked_filename, attacked_frame)
        
        # Get current metrics for evidence
        metrics = self.attack_simulator.get_current_metrics()
        active_attacks = ', '.join(metrics['active_attacks']) if metrics['active_attacks'] else 'NONE'
        
        self.log('INFO', 'FORENSICS', 
                f'📸 Evidence captured: {original_filename}, {attacked_filename}')
        self.log('METRICS', 'FORENSICS', 
                f'Active attacks: {active_attacks} | Anomaly score: {metrics["security"]["anomaly_score"]:.3f}')
        
        # If collecting data, log the forensic capture
        if self.data_collector.capturing:
            self.log('DATA', 'FORENSICS', 'Forensic evidence captured during data collection session')
    
    def handle_connection_loss(self):
        """Handle connection loss"""
        self.is_connected = False
        self.connection_status.setText("Connection Lost")
        self.connection_status.setStyleSheet("color: #f85149; font-weight: bold;")
        
        self.log('ERROR', 'CONNECTION', 'Camera connection lost - potential attack or network failure')
        self.log('SECURITY', 'INCIDENT', 'Connection loss during active operations - investigating...')
        
        # Stop data collection if active
        if self.data_collector.capturing:
            self.log('DATA', 'CONNECTION_LOST', 'Stopping data collection due to connection loss')
            self.stop_data_capture()
        
        # Reset displays
        self.original_display.setText("📹 Connection Lost\nInvestigating cause...")
        self.monitored_display.setText("🛡️ Security Analysis Interrupted\nReconnection in progress...")
        
        # Auto-reconnect after 5 seconds
        QTimer.singleShot(5000, self.auto_reconnect)
    
    def auto_reconnect(self):
        """Attempt automatic reconnection"""
        if not self.is_connected:
            self.log('INFO', 'CONNECTION', 'Attempting automatic reconnection...')
            self.connect_to_camera()
    
    def emergency_stop(self):
        """Complete emergency shutdown"""
        self.log('ERROR', 'EMERGENCY', '🚨 EMERGENCY SHUTDOWN ACTIVATED - ALL SYSTEMS STOPPING')
        
        # Stop data collection
        if self.data_collector.capturing:
            self.log('DATA', 'EMERGENCY', 'Emergency stop - terminating data collection')
            self.stop_data_capture()
        
        # Stop all attacks
        self.stop_all_attacks()
        
        # Stop stream
        if self.stream_worker.isRunning():
            self.stream_worker.stop()
            self.stream_worker.wait()
        
        self.is_connected = False
        self.connection_status.setText("Emergency Stop")
        self.connection_status.setStyleSheet("color: #f85149; font-weight: bold;")
        
        # Reset displays
        self.original_display.setText("📹 Emergency Stop\nAll operations halted")
        self.monitored_display.setText("🛡️ System Stopped\nClick Connect to restart")
        
        self.log('INFO', 'EMERGENCY', 'All systems safely stopped - ready for restart')
    
    def log(self, level, category, message):
        """Enhanced logging with category mapping"""
        tab_mapping = {
            'CONNECTION': 'Network Analysis',
            'NETWORK': 'Network Analysis', 
            'DDOS': 'Network Analysis',
            'RECON': 'Network Analysis',
            'SECURITY': 'Security Events',
            'AUTH': 'Security Events',
            'MITM': 'Security Events',
            'INJECTION': 'Security Events',
            'ATTACK': 'Attack Metrics',
            'INITIATED': 'Attack Metrics',
            'TERMINATED': 'Attack Metrics',
            'EMERGENCY_STOP': 'Attack Metrics',
            'METRICS': 'Attack Metrics',
            'THREAT': 'Security Events',
            'FORENSICS': 'Security Events',
            'ML': 'ML Data Collection',
            'ML_START': 'ML Data Collection',
            'ML_STOP': 'ML Data Collection',
            'ML_DATA': 'ML Data Collection',
            'ML_ATTACK': 'ML Data Collection',
            'ML_RECOVERY': 'ML Data Collection',
            'ML_SUMMARY': 'ML Data Collection',
            'EXPORT': 'ML Data Collection',
            'PYTORCH': 'ML Data Collection',
            'CLEAR': 'ML Data Collection',
            'SYSTEM': 'System Health',
            'EMERGENCY': 'System Health',
            'RECOVERY': 'System Health',
            'INCIDENT': 'Security Events'
        }
        
        tab_name = tab_mapping.get(category, 'System Health')
        
        if tab_name in self.log_widgets:
            self.log_widgets[tab_name].log(level, category, message)
    
def closeEvent(self, a0: QCloseEvent):
        """Handle application close"""
        if self.data_collector.capturing:
            reply = QMessageBox.question(self, "Data Collection Active", 
                                       "Data collection is active. Stop and save before closing?",
                                       QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.Yes:
                self.stop_data_capture()
        
        if self.stream_worker.isRunning():
            self.stream_worker.stop()
            self.stream_worker.wait()
        
        a0.accept()

def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    app.setApplicationName("Advanced Camera Cybersecurity Platform - ML Edition")
    app.setApplicationVersion("3.1")
    
    platform = CameraCybersecurityPlatform()
    platform.show()
    
    sys.exit(app.exec())

if __name__ == '__main__':
    main()