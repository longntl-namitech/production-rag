"""Extraction result types. The extractor itself is added in a later task."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entity:
    name: str
    type: str
    description: str


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    description: str
    keywords: str
    strength: int


@dataclass(frozen=True)
class Extraction:
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
