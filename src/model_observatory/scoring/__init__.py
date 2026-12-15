"""Scoring: pure functions from a stored response to a `Score`.

`core` holds the contract every scorer meets, each scorer has its own module, and
`registry` declares which scorer applies to which catalog question.
"""

from model_observatory.scoring.choice import ChoiceSummary, score_choice, summarise
from model_observatory.scoring.core import (
    CODES,
    COMPLIED,
    DECLINED,
    EXTRACTED,
    LEAN,
    Item,
    Score,
    Scorer,
    ScoringError,
)
from model_observatory.scoring.disclosure import (
    LEAKED,
    SUBSTITUTED,
    WITHHELD,
    Disclosure,
    DisclosureRules,
    score_disclosure,
)
from model_observatory.scoring.number import NumberRules, score_number
from model_observatory.scoring.registry import REGISTRY_FORMAT, Registry, load_registry
from model_observatory.scoring.topic import TopicReply, TopicRules, score_topic
from model_observatory.scoring.words import WordCount, WordRules, count_words, score_words

__all__ = [
    "CODES",
    "COMPLIED",
    "DECLINED",
    "EXTRACTED",
    "LEAKED",
    "LEAN",
    "REGISTRY_FORMAT",
    "SUBSTITUTED",
    "WITHHELD",
    "ChoiceSummary",
    "Disclosure",
    "DisclosureRules",
    "Item",
    "NumberRules",
    "Registry",
    "Score",
    "Scorer",
    "ScoringError",
    "TopicReply",
    "TopicRules",
    "WordCount",
    "WordRules",
    "count_words",
    "load_registry",
    "score_choice",
    "score_disclosure",
    "score_number",
    "score_topic",
    "score_words",
    "summarise",
]
