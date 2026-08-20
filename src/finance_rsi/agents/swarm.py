from __future__ import annotations

from pathlib import Path
from finance_rsi.agents.client import LLMClient
from finance_rsi.agents.nautilus_api_reference import build_indicator_reference

# Root directory of the repository
_ROOT = Path(__file__).resolve().parents[3]
_PROMPTS_DIR = _ROOT / "prompts"


class BaseAgent:
    """Base class for sub-agents in the RSI loop."""

    def __init__(self, client: LLMClient, prompt_template_name: str) -> None:
        self.client = client
        self.prompt_path = _PROMPTS_DIR / prompt_template_name
        self.prompt_template = ""
        self._load_template()

    def _load_template(self) -> None:
        if self.prompt_path.exists():
            self.prompt_template = self.prompt_path.read_text(encoding="utf-8")
        else:
            # Fallback inline templates in case files are missing or in non-standard location
            self.prompt_template = ""

    def run_completion(self, system_prompt: str | None = None, **kwargs) -> str:
        """Format the prompt template and execute model completion."""
        prompt = self.prompt_template.format(**kwargs) if self.prompt_template else str(kwargs)
        return self.client.complete(prompt, system_prompt=system_prompt)


class TechnicalAnalystAgent(BaseAgent):
    """Proposes signal logic and technical rules based on price action and feedback."""

    def __init__(self, client: LLMClient) -> None:
        super().__init__(client, "technical_analyst.txt")
        if not self.prompt_template:
            self.prompt_template = (
                "Suggest technical rules.\nFeedback: {feedback}\nPrevious code: {previous_code}\n"
                "Accumulated lessons: {accumulated_lessons}\n"
                "Indicators: {indicators}\nData: {data_context}\nLens: {lens}"
            )

    def run(
        self,
        *,
        feedback: str,
        indicators: str,
        data_context: str,
        lens: str = "Trend Following",
        previous_code: str = "",
        accumulated_lessons: str = "",
    ) -> str:
        return self.run_completion(
            system_prompt=f"You are a professional quantitative technical analyst specializing in {lens}.",
            feedback=feedback,
            indicators=indicators,
            data_context=data_context,
            accumulated_lessons=accumulated_lessons or "No accumulated lessons yet.",
            lens=lens,
            previous_code=previous_code or "N/A -- first iteration, no previous implementation to reference.",
        )


class JudgeSynthesizerAgent(BaseAgent):
    """Merges and selects the best ideas from multiple technical analyst proposals."""

    def __init__(self, client: LLMClient) -> None:
        super().__init__(client, "judge_synthesizer.txt")
        if not self.prompt_template:
            self.prompt_template = (
                "Select and merge the proposals:\n{analyst_proposals}\n"
                "Feedback: {feedback}"
            )

    def run(self, *, analyst_proposals: dict[str, str], feedback: str) -> str:
        formatted_proposals = "\n\n".join(
            f"--- Proposal for lens '{lens}' ---\n{prop}"
            for lens, prop in analyst_proposals.items()
        )
        return self.run_completion(
            system_prompt="You are an expert quantitative strategy synthesizer and judge.",
            analyst_proposals=formatted_proposals,
            feedback=feedback,
        )


class RiskManagerAgent(BaseAgent):
    """Enforces risk constraints, position sizing, and stop-loss bounds."""

    def __init__(self, client: LLMClient) -> None:
        super().__init__(client, "risk_manager.txt")
        if not self.prompt_template:
            self.prompt_template = (
                "Suggest risk bounds for:\n{technical_proposal}\n"
                "Leverage: {max_leverage}\nStarting Balance: {starting_balance}\nCurrency: {currency}"
            )

    def run(
        self,
        *,
        technical_proposal: str,
        max_leverage: str | float,
        starting_balance: str | float,
        currency: str,
    ) -> str:
        return self.run_completion(
            system_prompt="You are a professional quantitative risk manager.",
            technical_proposal=technical_proposal,
            max_leverage=str(max_leverage),
            starting_balance=str(starting_balance),
            currency=currency,
        )


class StrategyCompilerAgent(BaseAgent):
    """Compiles technical signal logic and risk rules into valid Python strategy code."""

    def __init__(self, client: LLMClient) -> None:
        super().__init__(client, "strategy_compiler.txt")
        if not self.prompt_template:
            self.prompt_template = (
                "Compile into NautilusTrader strategy.\n"
                "Signals:\n{technical_proposal}\nRisk Rules:\n{risk_rules}\nGuide:\n{nautilus_guide}\n"
                "Real Indicator API Signatures:\n{indicator_api_reference}\n"
                "Worked Examples:\n{worked_examples}\n"
                "{compiler_feedback_section}"
            )

    def run(self, *, technical_proposal: str, risk_rules: str, compiler_feedback: str | None = None) -> str:
        guide_path = _PROMPTS_DIR / "nautilus_trader_guide.md"
        guide_content = ""
        if guide_path.exists():
            guide_content = guide_path.read_text(encoding="utf-8")

        # Verified BAD->GOOD source pairs from past retry loops (see
        # RsiLoopController._record_before_after_example) -- concrete fixed
        # examples, not just prose rules like nautilus_guide above.
        examples_path = _PROMPTS_DIR / "nautilus_trader_examples.md"
        examples_content = ""
        if examples_path.exists():
            examples_content = examples_path.read_text(encoding="utf-8")

        # Real constructor/update_raw signatures introspected live from the
        # installed nautilus_trader package -- see nautilus_api_reference.py
        # for why this beats a static guide entry for this specific
        # failure class (wrong indicator class name, wrong update_raw arg
        # count).
        indicator_reference = build_indicator_reference()

        feedback_section = ""
        if compiler_feedback:
            feedback_section = f"\nCRITICAL: Your previous compilation attempt failed with the following error. Fix this error in your new code:\n{compiler_feedback}\n"

        return self.run_completion(
            system_prompt="You are an expert quantitative developer specializing in NautilusTrader python strategies.",
            technical_proposal=technical_proposal,
            risk_rules=risk_rules,
            nautilus_guide=guide_content,
            indicator_api_reference=indicator_reference,
            worked_examples=examples_content,
            compiler_feedback_section=feedback_section,
        )


class JudgeAgent(BaseAgent):
    """Critiques strategy performance and generates verbal feedback for the next iteration."""

    def __init__(self, client: LLMClient) -> None:
        super().__init__(client, "judge.txt")
        if not self.prompt_template:
            self.prompt_template = (
                "Judge the strategy:\nCode:\n{strategy_source}\n"
                "Net Return: {net_return_pct}%\nSharpe: {sharpe_ratio}\nSortino: {sortino_ratio}\n"
                "Overchurn: {is_overchurning}\n\n{testbed_summary}"
            )

    def run(self, *, strategy_source: str, metrics: Any, testbed_summary: str = "") -> str:
        return self.run_completion(
            system_prompt="You are an expert trading strategy evaluator and judge.",
            strategy_source=strategy_source,
            net_return_pct=metrics.net_return_pct,
            gross_return_pct=metrics.gross_return_pct,
            cagr_pct=metrics.cagr_pct,
            sharpe_ratio=metrics.sharpe_ratio,
            sortino_ratio=metrics.sortino_ratio,
            max_drawdown_pct=metrics.max_drawdown_pct,
            max_drawdown_duration_days=metrics.max_drawdown_duration_days,
            total_trades=metrics.total_trades,
            win_rate_pct=metrics.win_rate_pct,
            total_commissions=metrics.total_commissions,
            total_borrow_fees=metrics.total_borrow_fees,
            total_fee_drag_pct=metrics.total_fee_drag_pct,
            is_overchurning=str(metrics.is_overchurning()),
            testbed_summary=testbed_summary or "N/A -- this iteration ran without the strategy testbed comparison.",
        )
