from __future__ import annotations

import json
import os
import urllib.request
import urllib.error
from pathlib import Path
from typing import Protocol


class LLMClient(Protocol):
    """Protocol for pluggable language model clients."""

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        """Get a completion from the language model."""
        ...


class MockLLMClient:
    """Mock LLM client returning pre-configured responses for deterministic testing."""

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self.responses = responses or {}
        self.last_prompt: str | None = None
        self.last_system_prompt: str | None = None

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt

        # Find any matching key in the configured responses (substring match is fine for tests)
        for key, value in self.responses.items():
            if key in prompt:
                return value

        # Default fallback response if no match is found
        return "Mock LLM response"


class GeminiLLMClient:
    """Gemini API client using standard urllib to avoid dependencies."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-3.5-flash", oauth_token: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.oauth_token = oauth_token or os.environ.get("GEMINI_OAUTH_TOKEN", "")
        self.model = model
        self._auth_credentials = None
        self._google_auth_failed = False
        
        self._agy_token_path = Path("/Users/jonathanarndt/.gemini/antigravity-cli/antigravity-oauth-token")
        self._agy_token_data = None

        # Try loading Antigravity oauth credentials first
        if not self.api_key and not self.oauth_token and self._agy_token_path.exists():
            try:
                self._agy_token_data = json.loads(self._agy_token_path.read_text())
            except Exception:
                pass

        # Attempt to load Application Default Credentials if no keys/tokens are set
        if not self.api_key and not self.oauth_token and not self._agy_token_data:
            try:
                import google.auth
                credentials, _ = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/generative-language"]
                )
                self._auth_credentials = credentials
            except Exception:
                self._google_auth_failed = True

    def _refresh_agy_token(self) -> str:
        from datetime import datetime, timezone, timedelta
        if not self._agy_token_data:
            return ""
        
        # Check expiry
        expiry_str = self._agy_token_data["token"]["expiry"]
        try:
            expiry_dt = datetime.fromisoformat(expiry_str)
            if expiry_dt > datetime.now(expiry_dt.tzinfo):
                return self._agy_token_data["token"]["access_token"]
        except Exception:
            pass

        # Refresh the token
        refresh_token = self._agy_token_data["token"]["refresh_token"]
        client_id = "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com"
        
        url = "https://oauth2.googleapis.com/token"
        data = {
            "client_id": client_id,
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        req = urllib.request.Request(
            url,
            data=urllib.parse.urlencode(data).encode("utf-8"),
            headers=headers,
            method="POST"
        )
        
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                new_access_token = res_data["access_token"]
                
                # Update and write back
                self._agy_token_data["token"]["access_token"] = new_access_token
                expires_in = res_data.get("expires_in", 3600)
                tz = expiry_dt.tzinfo if 'expiry_dt' in locals() else timezone.utc
                self._agy_token_data["token"]["expiry"] = (datetime.now(tz) + timedelta(seconds=expires_in)).isoformat()
                
                self._agy_token_path.write_text(json.dumps(self._agy_token_data))
                return new_access_token
        except Exception as e:
            # Fall back to existing token if refresh fails
            return self._agy_token_data["token"]["access_token"]

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        token = self.oauth_token
        
        # 1. Resolve token using Antigravity OAuth details if available
        if not token and not self.api_key and self._agy_token_data:
            try:
                token = self._refresh_agy_token()
            except Exception:
                pass
                
        # 2. Resolve token if using ADC credentials
        if not token and not self.api_key and self._auth_credentials:
            try:
                import google.auth.transport.requests
                auth_req = google.auth.transport.requests.Request()
                self._auth_credentials.refresh(auth_req)
                token = self._auth_credentials.token
            except Exception as e:
                raise RuntimeError(f"Failed to refresh Google OAuth token: {e}") from e

        if not self.api_key and not token:
            raise ValueError(
                "Gemini authentication failed. Please set GEMINI_API_KEY, GEMINI_OAUTH_TOKEN, "
                "or authenticate locally via 'gcloud auth application-default login'."
            )

        if token:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            }
        else:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
            headers = {"Content-Type": "application/json"}
        
        contents = [{"parts": [{"text": prompt}]}]
        body: dict = {"contents": contents}
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                return res_data["candidates"][0]["content"]["parts"][0]["text"]
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8")
            raise RuntimeError(f"Gemini API HTTP Error {e.code}: {err_msg}") from e
        except Exception as e:
            raise RuntimeError(f"Gemini API request failed: {e}") from e


class OpenAILLMClient:
    """OpenAI API client using standard urllib to avoid dependencies."""

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable or argument is required")

        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        body = {
            "model": self.model,
            "messages": messages,
        }

        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                return res_data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8")
            raise RuntimeError(f"OpenAI API HTTP Error {e.code}: {err_msg}") from e
        except Exception as e:
            raise RuntimeError(f"OpenAI API request failed: {e}") from e


class AgyLLMClient:
    """LLM client that routes requests through the local 'agy' CLI wrapper."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model
        self.agy_path = "/Users/jonathanarndt/.local/bin/agy"

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        import subprocess
        
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"System Instructions:\n{system_prompt}\n\nUser Input:\n{prompt}"

        cmd = [self.agy_path, "--print", full_prompt, "--dangerously-skip-permissions"]
        if self.model:
            cmd.extend(["--model", self.model])

        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            out = res.stdout.strip()
            if not out:
                err = res.stderr.strip()
                raise RuntimeError(f"agy CLI returned empty response. Stderr: {err}")
            return out
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"agy CLI execution failed (exit code {e.returncode}): {e.stderr}") from e
        except Exception as e:
            raise RuntimeError(f"Failed to execute agy CLI: {e}") from e


class ClaudeCLILLMClient:
    """LLM client that invokes the Claude Code CLI directly against a
    locally-hosted Ollama model via Claude Code's native Anthropic API
    compatibility. Same Strategy-pattern shape as
    AgyLLMClient/GeminiLLMClient/OpenAILLMClient -- a drop-in LLMClient.

    `alias` is a lookup key into ALIAS_MODELS (matching the ~/.zshrc alias
    names this originally shelled out to, e.g. claude-gemma/claude-abliterated)
    rather than an actual shell alias -- the CLI binary and model are invoked
    directly via argv, with no shell in between. That also means the prompt
    can be passed as a plain argv element instead of through an env-var
    indirection: subprocess.run with a list argv never re-parses it, so
    prompts containing quotes/backticks/$() (common in LLM-generated strategy
    code, tracebacks, and judge critiques) can't trigger shell injection
    either way -- there's just no shell layer left to sidestep.
    """

    ALIAS_MODELS = {
        "claude-coder": "qwen-coder:32k",
        "claude-litellm": "qwen-coder:32k",
        "claude-gemma": "gemma4:32k",
        "claude-abliterated": "gemma-abliterated:32k",
        "claude-deepseek": "deepseek-r1:32k",
    }
    """Mirrors the model mapping in ~/.zshrc's claude-* aliases."""

    def __init__(self, alias: str = "claude-gemma", timeout: int = 900) -> None:
        # 900, not 600: observed live on the finance-rsi LXC -- a single,
        # non-concurrent call with a large prompt (e.g. loop.py's guide-dedup
        # check, which sends the whole guide file plus a full failed
        # strategy source) can legitimately take close to 10 minutes on a
        # local model. This isn't a hang, just slow; the timeout should give
        # genuinely-in-progress generation room rather than kill it.
        if alias not in self.ALIAS_MODELS:
            raise ValueError(
                f"Unknown alias {alias!r}; expected one of {sorted(self.ALIAS_MODELS)}"
            )
        self.alias = alias
        self.timeout = timeout

    _NOISE_PREFIXES = ("⚠", "Restored session:", "Shell cwd was reset")
    """Claude Code CLI startup noise observed on stdout that isn't part of
    the model's actual response -- stripped before returning."""

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        import os
        import subprocess

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"System Instructions:\n{system_prompt}\n\nUser Input:\n{prompt}"

        localai_host = os.environ["LOCALAI_HOST"]
        env = {
            **os.environ,
            "ANTHROPIC_BASE_URL": f"http://{localai_host}:11434",
            "ANTHROPIC_AUTH_TOKEN": "ollama",
            # Unused by Ollama (which only checks ANTHROPIC_AUTH_TOKEN) but
            # required to be *present* by --bare mode below -- any non-empty
            # value satisfies it.
            "ANTHROPIC_API_KEY": "ollama",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "65536",
        }
        model = self.ALIAS_MODELS[self.alias]
        cmd = [
            "claude",
            # Without --bare, Claude Code falls back to checking OAuth/keychain
            # login when it doesn't fully trust the env-based auth, which fails
            # in a fresh container with neither. --bare forces auth to come
            # strictly from ANTHROPIC_API_KEY, skipping that check entirely --
            # verified against a real container run (see finance/CHANGELOG.md).
            "--bare",
            "--model", model,
            "-p", full_prompt,
            "--dangerously-skip-permissions",
        ]

        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env,
                stdin=subprocess.DEVNULL,
                timeout=self.timeout,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            # The CLI's own noise (auth/connector warnings) lands on stderr on
            # every call, successful or not -- the actual failure reason is
            # frequently on stdout instead. Surface both, or failures are
            # undiagnosable (see CHANGELOG: a real crash once surfaced only
            # the harmless recurring connector warning here).
            raise RuntimeError(
                f"{self.alias} CLI execution failed (exit code {e.returncode}).\n"
                f"stdout: {e.stdout}\nstderr: {e.stderr}"
            ) from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"{self.alias} CLI timed out after {e.timeout}s") from e

        lines = [
            line for line in res.stdout.splitlines()
            if not line.strip().startswith(self._NOISE_PREFIXES)
        ]
        out = "\n".join(lines).strip()
        if not out:
            err = res.stderr.strip()
            raise RuntimeError(f"{self.alias} CLI returned empty response. Stderr: {err}")
        return out


class RetryingLLMClient:
    """Decorator (GoF) wrapping any LLMClient with retry-with-backoff around
    .complete(). Protects against transient failures -- network blips, CLI
    crashes, subprocess hiccups -- that would otherwise kill a long-running
    RSI loop outright.

    This is a distinct failure class from what RsiLoopController.step()
    already retries: its compile-retry loop only wraps *validating the code
    the LLM returned* (compile_strategy_classes / the smoke test), not the
    LLM call itself (self.compiler_agent.run(...) sits outside that
    try/except). A transient failure *making* the call -- not a bad response
    -- currently isn't retried anywhere and kills the whole script. Wrapping
    the client itself, rather than patching every call site in loop.py,
    fixes this once for every agent call and every LLMClient implementation
    (Gemini/OpenAI/agy/ClaudeCLI alike), consistent with the Strategy-pattern
    shape of LLMClient -- a decorator is just another interchangeable
    LLMClient.
    """

    def __init__(self, client: LLMClient, max_retries: int = 3, backoff_seconds: float = 5.0) -> None:
        self.client = client
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        import time

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self.client.complete(prompt, system_prompt=system_prompt)
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    wait = self.backoff_seconds * attempt
                    print(
                        f"--- LLM call failed (attempt {attempt}/{self.max_retries}): {e} "
                        f"-- retrying in {wait:.0f}s ---"
                    )
                    time.sleep(wait)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts") from last_error


def get_llm_client() -> LLMClient:
    """Create and return LLMClient based on available environment variables."""
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_OAUTH_TOKEN"):
        return RetryingLLMClient(GeminiLLMClient())
    if os.environ.get("OPENAI_API_KEY"):
        return RetryingLLMClient(OpenAILLMClient())
    # Explicit opt-in to a local Claude Code CLI alias (e.g. CLAUDE_RSI_CLI_ALIAS=claude-gemma)
    cli_alias = os.environ.get("CLAUDE_RSI_CLI_ALIAS")
    if cli_alias and os.environ.get("PYTEST_CURRENT_TEST") is None:
        return RetryingLLMClient(ClaudeCLILLMClient(alias=cli_alias))
    # Check if we should use local agy CLI client (but avoid doing so inside unit tests)
    if os.environ.get("PYTEST_CURRENT_TEST") is None:
        agy_path = Path("/Users/jonathanarndt/.local/bin/agy")
        if agy_path.exists():
            return RetryingLLMClient(AgyLLMClient())
    # Fallback to Mock client for offline/default runs -- not retried, since
    # retrying a deterministic canned response is pointless and could mask a
    # real test bug behind a transient-looking retry loop.
    return MockLLMClient()

