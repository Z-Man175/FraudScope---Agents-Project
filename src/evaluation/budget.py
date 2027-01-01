"""A per-case LLM call budget for the evaluation (criterion: "the five-call budget").

`BudgetedClient` wraps the shared `LLMClient`. Every investigator and reviewer call for one case
counts against that case's budget. Once a case has used its budget, further calls do not reach the
model: they return a marker the agents cannot parse, so the investigator and the reviewer take their
own documented deterministic fallbacks (flagged in the case). Exhausted calls are logged with
mode `budget_exhausted`, so the call log shows exactly where the budget bit.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from src.orchestrator.llm_client import LLMClient, LLMResponse, _sha256_text

EXHAUSTED_MARKER = "CALL_BUDGET_EXHAUSTED"


class BudgetedClient:
    def __init__(self, client: LLMClient, max_calls_per_case: int = 5) -> None:
        self.client = client
        self.max_calls = int(max_calls_per_case)  # 0 or less = unlimited
        self.scope = ""  # e.g. the setup name, so B/C/D runs of the same case are counted apart
        self.real_calls: Counter[tuple[str, str]] = Counter()
        self.blocked_calls: Counter[tuple[str, str]] = Counter()

    # the agents only use .generate() and .config
    @property
    def config(self):
        return self.client.config

    def generate(self, prompt: str, system_prompt: str = "", schema_hint: dict | None = None,
                 case_id: str | None = None, step_name: str = "unknown") -> LLMResponse:
        key = (self.scope, str(case_id))
        if self.max_calls > 0 and self.real_calls[key] >= self.max_calls:
            self.blocked_calls[key] += 1
            resp = LLMResponse(
                content=EXHAUSTED_MARKER, mode="budget_exhausted", model_version=self.client.config.model_version,
                prompt_version=self.client.config.prompt_version, seed=self.client.config.seed, latency_ms=0.0,
                input_tokens_est=0, output_tokens_est=0, estimated_cost_usd=0.0,
                input_hash=_sha256_text(f"{system_prompt}\n---\n{prompt}"), output_hash=_sha256_text(EXHAUSTED_MARKER),
                case_id=case_id, step_name=step_name,
                fallback_reason=f"call budget of {self.max_calls} per case used up",
            )
            self.client._append_log(resp)
            return resp
        self.real_calls[key] += 1
        return self.client.generate(prompt, system_prompt=system_prompt, schema_hint=schema_hint,
                                    case_id=case_id, step_name=step_name)

    def __getattr__(self, name: str) -> Any:  # get_usage_summary() etc.
        return getattr(self.client, name)

    def stats(self) -> dict[str, dict[str, float]]:
        """Per scope: cases, mean/max real calls per case, cases that hit the budget."""
        out: dict[str, dict[str, float]] = {}
        by_scope: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for key in set(self.real_calls) | set(self.blocked_calls):
            by_scope[key[0]].append(key)
        for scope, keys in by_scope.items():
            calls = [self.real_calls[k] for k in keys]
            hit = sum(1 for k in keys if self.blocked_calls[k] > 0)
            out[scope] = {
                "cases": float(len(keys)),
                "mean_calls_per_case": round(sum(calls) / len(keys), 3) if keys else 0.0,
                "max_calls_per_case": float(max(calls) if calls else 0),
                "cases_hitting_budget": float(hit),
                "blocked_calls": float(sum(self.blocked_calls[k] for k in keys)),
                "budget": float(self.max_calls),
            }
        return out
