from __future__ import annotations

from finance_rsi.agents.client import MockLLMClient
from finance_rsi.agents.swarm import (
    TechnicalAnalystAgent,
    RiskManagerAgent,
    StrategyCompilerAgent,
)


def test_technical_analyst_agent():
    client = MockLLMClient(
        responses={
            "indicators": "Technical Analyst Output: Cross SMA 10 and SMA 30."
        }
    )
    agent = TechnicalAnalystAgent(client)
    res = agent.run(
        feedback="Reduce overchurning",
        indicators="SimpleMovingAverage",
        data_context="BTCUSDT daily bars",
    )
    assert "Technical Analyst Output" in res
    assert client.last_system_prompt == "You are a professional quantitative technical analyst specializing in Trend Following."
    assert "Reduce overchurning" in client.last_prompt


def test_risk_manager_agent():
    client = MockLLMClient(
        responses={
            "leverage": "Risk Manager Output: Use 1% of equity per trade, stop-loss at 2%."
        }
    )
    agent = RiskManagerAgent(client)
    res = agent.run(
        technical_proposal="SMA Cross",
        max_leverage=2.0,
        starting_balance=10000.0,
        currency="USD",
    )
    assert "Risk Manager Output" in res
    assert client.last_system_prompt == "You are a professional quantitative risk manager."
    assert "SMA Cross" in client.last_prompt
    assert "2.0" in client.last_prompt


def test_strategy_compiler_agent():
    client = MockLLMClient(
        responses={
            "Compile": "Strategy Compiler Output: class SmaStrategy(Strategy): pass"
        }
    )
    agent = StrategyCompilerAgent(client)
    res = agent.run(
        technical_proposal="SMA Cross",
        risk_rules="Stop loss 2%",
    )
    assert "Strategy Compiler Output" in res
    assert client.last_system_prompt == "You are an expert quantitative developer specializing in NautilusTrader python strategies."
    assert "SMA Cross" in client.last_prompt
    assert "Stop loss 2%" in client.last_prompt


def test_gemini_client_mock_http():
    import json
    from unittest.mock import patch, MagicMock
    from finance_rsi.agents.client import GeminiLLMClient

    mock_response_data = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Gemini technical suggestion text"}
                    ]
                }
            }
        ]
    }

    mock_conn = MagicMock()
    mock_conn.read.return_value = json.dumps(mock_response_data).encode("utf-8")
    mock_conn.__enter__.return_value = mock_conn

    with patch("urllib.request.urlopen", return_value=mock_conn) as mock_urlopen:
        client = GeminiLLMClient(api_key="test-api-key")
        res = client.complete("Hello", system_prompt="Be a judge")
        assert res == "Gemini technical suggestion text"
        
        # Verify correct URL and method
        args, kwargs = mock_urlopen.call_args
        req = args[0]
        assert "key=test-api-key" in req.full_url
        assert req.method == "POST"


def test_openai_client_mock_http():
    import json
    from unittest.mock import patch, MagicMock
    from finance_rsi.agents.client import OpenAILLMClient

    mock_response_data = {
        "choices": [
            {
                "message": {
                    "content": "OpenAI technical response text"
                }
            }
        ]
    }

    mock_conn = MagicMock()
    mock_conn.read.return_value = json.dumps(mock_response_data).encode("utf-8")
    mock_conn.__enter__.return_value = mock_conn

    with patch("urllib.request.urlopen", return_value=mock_conn) as mock_urlopen:
        client = OpenAILLMClient(api_key="test-openai-key")
        res = client.complete("Hello", system_prompt="Be an analyst")
        assert res == "OpenAI technical response text"
        
        # Verify correct headers and url
        args, kwargs = mock_urlopen.call_args
        req = args[0]
        assert "Bearer test-openai-key" in req.headers["Authorization"]
        assert req.method == "POST"


def test_judge_synthesizer_agent():
    from finance_rsi.agents.swarm import JudgeSynthesizerAgent
    client = MockLLMClient(
        responses={
            "synthesize": "Judge Synthesizer Output: Combined SMA & RSI strategy."
        }
    )
    agent = JudgeSynthesizerAgent(client)
    res = agent.run(
        analyst_proposals={
            "Trend Following": "Use SMA 10",
            "Mean Reversion": "Use RSI 30",
        },
        feedback="Avoid overchurning",
    )
    assert "Judge Synthesizer Output" in res
    assert client.last_system_prompt == "You are an expert quantitative strategy synthesizer and judge."
    assert "Trend Following" in client.last_prompt
    assert "Use RSI 30" in client.last_prompt
    assert "Avoid overchurning" in client.last_prompt

