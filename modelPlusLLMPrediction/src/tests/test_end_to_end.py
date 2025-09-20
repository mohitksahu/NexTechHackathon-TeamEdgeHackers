"""
End-to-end smoke test for the starter pipeline.
Run manually: python3 -m src.tests.test_end_to_end
"""

def test_e2e():
    from core.preprocessor import Preprocessor
    from core.policy_engine import PolicyEngine
    from core.llm_agent import LLMAgent
    from core.decision_maker import DecisionMaker

    pre = Preprocessor()
    evt = pre.normalize({
        'event_id':'e','timestamp':'2025-09-20T12:00:00Z',
        'src_ip':'1.1.1.1','dst_ip':'2.2.2.2',
        'rf':{'label':'x','confidence':0.5}, 'ae':{'anomaly_score':0.2},
        'event_history':[]
    })
    dec = DecisionMaker(PolicyEngine('configs/thresholds.yaml'), LLMAgent('configs/llm_config.yaml'))
    out = dec.decide(evt)
    assert 'action' in out and 'target' in out and 'reason' in out

if __name__ == "__main__":
    test_e2e()
    print("test_end_to_end: OK")
