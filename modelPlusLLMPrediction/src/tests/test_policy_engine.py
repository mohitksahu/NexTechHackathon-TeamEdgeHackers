"""
Basic smoke test for PolicyEngine.
Run manually: python3 -m src.tests.test_policy_engine
"""

def test_policy_trivial():
    from core.policy_engine import PolicyEngine
    pe = PolicyEngine(config_path='configs/thresholds.yaml')
    evt = {'rf': {'confidence': 0.0}, 'ae': {'anomaly_score': 0.0}, 'event_history': []}
    decision = pe.immediate_decision(evt)
    assert decision in {None, 'Ignore'}

if __name__ == "__main__":
    test_policy_trivial()
    print("test_policy_engine: OK")
