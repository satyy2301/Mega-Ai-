from app.agents.base import BaseAgent
from app.agents.orchestrator import OrchestratorAgent
from app.agents.decomposition import DecompositionAgent
from app.agents.retrieval import RetrievalAgent
from app.agents.critique import CritiqueAgent
from app.agents.synthesis import SynthesisAgent
from app.agents.compression import CompressionAgent
from app.agents.meta import MetaAgent

AGENT_REGISTRY: dict[str, type] = {
    "decomposition": DecompositionAgent,
    "retrieval": RetrievalAgent,
    "critique": CritiqueAgent,
    "synthesis": SynthesisAgent,
    "compression": CompressionAgent,
}

__all__ = [
    "BaseAgent", "OrchestratorAgent", "DecompositionAgent", "RetrievalAgent",
    "CritiqueAgent", "SynthesisAgent", "CompressionAgent", "MetaAgent",
    "AGENT_REGISTRY",
]
