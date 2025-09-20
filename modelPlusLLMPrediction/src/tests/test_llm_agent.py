"""
Basic smoke test for LLMAgent mock.
Run manually: python3 -m src.tests.test_llm_agent
"""

def test_llm_mock():
    from core.llm_agent import LLMAgent
    agent = LLMAgent(config_path='configs/llm_config.yaml')
    evt = {'rf': {'label':'test','confidence':0.95}, 'ae': {'anomaly_score':0.9}, 'src_ip':'1.2.3.4'}
    out = agent.reason(evt)
    assert 'action' in out and 'target' in out and 'reason' in out

if __name__ == "__main__":
    test_llm_mock()
    print("test_llm_agent: OK")
