"""Verified memory: confirmed-only, versioned, hash-anchored case memory with hybrid retrieval.

Quick start (Setup D):

    from src.chain import InMemoryChain            # or src.chain.client.Web3Chain()
    from src.memory import VerifiedMemory, MemoryPolicy

    memory = VerifiedMemory("sqlite:///outputs/memory/mem.db", chain=InMemoryChain(),
                            policy=MemoryPolicy(excluded_patterns={"account_chain"}))
    memory.register_candidates(candidates_df)
    run_pipeline(candidates_df, history_df, setup="D",
                 confirmation_labels=oracle, **memory.pipeline_hooks())
"""

from src.memory.policy import MemoryPolicy, RetrievalContext, ScoringWeights
from src.memory.schemas import SCHEMA_VERSION, CaseEpisode, Outcome, episode_from_pipeline_record
from src.memory.store import IntegrityReport, VerifiedMemory, WriteResult

__all__ = [
    "SCHEMA_VERSION",
    "CaseEpisode",
    "IntegrityReport",
    "MemoryPolicy",
    "Outcome",
    "RetrievalContext",
    "ScoringWeights",
    "VerifiedMemory",
    "WriteResult",
    "episode_from_pipeline_record",
]
