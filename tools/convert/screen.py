"""The 2-bit screens of an artifact's heads (``--screen-heads``): Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5.

A screened head (include/infernix/ops/screened_head.h) scores every row of a head from its 2-bit copy
and computes only the near-best rows with the head itself. Two copies, both ``q2_g64_fp16`` in
``row_split_k128_v1`` (2.25 bits a weight) with ``grouped_mse_norm``'s scales, fitted from the LM
head's own source values, as the recipe finally has them (the checkpoint's ``lm_head``, unless the recipe
or ``--override`` replaces it; ``Recipe.effective_source``):

- ``screen/output_head`` [vocab, hidden]: every row of ``text/output_head`` in token order, read by the
  ``screened-lm-head`` fast path (Qwen3.8-Flash-Next: 248,320 x 2,560, 178.8 MB);
- ``screen/proposal_head`` [rows, hidden]: the rows of ``proposal/head`` in its order (the frequency
  shortlist of ``--proposal``), read by the MTP drafter's screened draft head (131,072 x 2,560,
  94.4 MB). Each row is quantized alone, so (with the default proposal source) these are the same bytes as those rows of the LM head's
  copy; a copy of their own keeps the draft screen one contiguous read of only the rows it drafts from.

Mistral 5's heads are 262,144 x 3,072 and, with ``--proposal``, 131,072 x 3,072 (design §6.1: ~226 MB and ~113 MB).
The engine's screen kernels do not take width 3,072 yet (ops::screened_head_width, design §9.9), so until they do an
engine binds neither copy.

They are extra parameters outside the logical model, added after every other parameter: the existing
tensors keep their bytes and their order, and an engine binds a copy only for the path that reads it.
"""

from __future__ import annotations

from .methods import grouped_mse_norm
from .model import Parameter
from .recipe import Recipe
from .sources.logical import LogicalSource

FORMAT = "q2_g64_fp16"
OUTPUT_HEAD = "screen/output_head"
PROPOSAL_HEAD = "screen/proposal_head"


def add_screen_heads(recipe: Recipe) -> None:
    """Adds the screens of the LM head and, when the recipe has one (``--proposal`` first), of the
    proposal head."""

    model = recipe.model
    # The heads whose screens an engine reads or will read: Flash-Next's (Qwen4ExpForCausalLM, 2,560 wide),
    # Qwen4-35B-A3B's (Qwen4MoeForCausalLM, 2,048) and Mistral 5's (MistralLarge5ForCausalLM, 3,072; module docstring).
    if model.config.get("architectures") not in (["Qwen4ExpForCausalLM"], ["Qwen4MoeForCausalLM"],
                                                 ["MistralLarge5ForCausalLM"]):
        raise ValueError("--screen-heads screens a Qwen4 or Mistral 5 artifact's heads (Qwen4ExpForCausalLM, "
                         "Qwen4MoeForCausalLM or MistralLarge5ForCausalLM)")
    if OUTPUT_HEAD in model.parameters or PROPOSAL_HEAD in model.parameters:
        raise ValueError("the head screens are already configured")
    head = model.parameters.get("text/output_head")
    if head is None or len(head.shape) != 2:
        raise ValueError("--screen-heads needs the text component's output head")
    model.add(Parameter(OUTPUT_HEAD, head.shape, _mirror(recipe, "text/output_head", head.shape), residency="screen"))
    recipe.add_parameter(OUTPUT_HEAD)
    recipe.assign(OUTPUT_HEAD, format=FORMAT, method=grouped_mse_norm)
    if "proposal/head" in model.parameters:
        proposal = model.parameters["proposal/head"]
        model.add(
            Parameter(PROPOSAL_HEAD, proposal.shape, _mirror(recipe, "proposal/head", proposal.shape), residency="screen")
        )
        recipe.add_parameter(PROPOSAL_HEAD)
        recipe.assign(PROPOSAL_HEAD, format=FORMAT, method=grouped_mse_norm)


def _mirror(recipe: Recipe, name: str, shape: tuple[int, ...]) -> LogicalSource:
    """The source of the head ``name`` as the recipe finally has it (a recipe, ``--override`` or a source split
    that replaces the head's values is followed), read when the screen is converted: the screen scores rows of the
    head the engine runs, so it must come from the same values."""
    return LogicalSource(shape, f"screen({name})", lambda begin, end: recipe.effective_source(name).values(begin, end))
