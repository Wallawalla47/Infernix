"""Logical parameters, components, and candidate packing groups used by recipes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .sources.logical import LogicalSource
from .sources.safetensors import SafetensorsSource

SourceFactory = Callable[[SafetensorsSource, str | None], LogicalSource]


@dataclass(frozen=True, slots=True)
class Parameter:
    name: str
    shape: tuple[int, ...]
    source: LogicalSource
    source_factory: SourceFactory | None = None
    inputs: tuple[str, ...] = ()
    direct_format: str = "bf16"
    residency: str = "text"

    @property
    def projection(self) -> bool:
        return bool(self.inputs)


@dataclass(slots=True)
class Model:
    components: dict
    parameters: dict[str, Parameter] = field(default_factory=dict)
    resources: dict[str, bytes] = field(default_factory=dict)
    packing_groups: list[tuple[str, ...]] = field(default_factory=list)
    # Groups the native loader needs as one parent (a vision tower's Q/K/V weights and biases): a recipe that
    # separates or mispacks one is refused at prepare time.
    required_groups: list[tuple[str, ...]] = field(default_factory=list)
    # Parameters whose stored format the native loader fixes (name -> format): a recipe override to another is refused.
    required_formats: dict[str, str] = field(default_factory=dict)
    token_count: int = 0
    special_token_ids: tuple[int, ...] = ()
    # A companion artifact (no text component): the text config of the target its components bind
    # to at load, and the Uses it declares for parameters the target binds.
    target: dict | None = None
    external_uses: tuple[tuple[str, str], ...] = ()
    # Components copied whole from an existing artifact (tools/convert/graft.py): their records are
    # here and the heads read their final hidden states, but they have no logical parameters.
    grafted: tuple[str, ...] = ()

    @property
    def config(self) -> dict:
        if "text" in self.components:
            return self.components["text"]["config"]
        if self.target is None:
            raise ValueError("a companion model needs its target's text config")
        return self.target

    def add(self, parameter: Parameter) -> None:
        if parameter.name in self.parameters:
            raise ValueError(f"duplicate logical parameter {parameter.name}")
        if parameter.source.shape != parameter.shape:
            raise ValueError(
                f"{parameter.name}: source shape differs from logical parameter"
            )
        self.parameters[parameter.name] = parameter

    def source(
        self, parameter: str, store: SafetensorsSource, format: str | None = None
    ) -> LogicalSource:
        item = self.parameters[parameter]
        if item.source_factory is None:
            raise ValueError(f"{parameter}: provide an explicit logical source")
        return item.source_factory(store, format)
