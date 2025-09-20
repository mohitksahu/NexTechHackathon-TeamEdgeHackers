
# Add this to the LLM agent for Llama 3.2 support
def format_llama_3_2_prompt(self, context):
    """Format prompt for Llama 3.2 3B Instruct"""
    
    system_prompt = '''You are a military cybersecurity expert analyzing network threats. 
Provide concise, actionable security recommendations.'''
    
    # Extract key information
    event = context.get('event', {})
    ml_analysis = context.get('ml_analysis', {})
    
    user_prompt = f'''Analyze this network security event:
    
Event ID: {event.get('event_id', 'N/A')}
Source IP: {event.get('src_ip', 'N/A')}
Destination IP: {event.get('dst_ip', 'N/A')}

ML Analysis:
- RF Classification: {ml_analysis.get('random_forest', {}).get('label', 'N/A')}
- RF Confidence: {ml_analysis.get('random_forest', {}).get('confidence', 'N/A')}
- Anomaly Score: {ml_analysis.get('autoencoder', {}).get('anomaly_score', 'N/A')}

Provide:
1. Threat assessment (High/Medium/Low)
2. Recommended action (block/quarantine/monitor/investigate)
3. Brief reasoning
4. Prevention strategies'''

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    return self.tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
