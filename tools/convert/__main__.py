"""Convert explicitly selected local weights into a Infernix v3 artifact."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from collections.abc import Mapping

from tools.artifact.reader import Artifact
from tools.artifact.writer import require_hard_links

from .resources import ResourceOverride
from .graft import Graft
from .official_recipes import RECIPES
from .pipeline import DEFAULT_MAX_BUFFERED_BYTES, convert
from .rebuild import rebuild_component
from .refresh import refresh
from .proposal import DEFAULT_RANKING, add_official_proposal, add_token_rank
from . import (dspine, dspine2, inkling2_loop, mistral5, muse_glimmer, muse_glimmer_assistant, muse_glimmer_nvfp4,
               muse_glimmer_vision, qwen4)
from .screen import add_screen_heads
from .qwen3_5 import build_model
from .recipe import Recipe
from .sources.safetensors import SafetensorsSource


def _open_named_source(path: Path):
    if path.suffix == ".gguf":
        from .sources.gguf import GGUFSource

        return GGUFSource(path)
    return SafetensorsSource(path)


class SourceInputs(Mapping):
    """Named optional sources are opened only when a recipe or component requests one."""

    def __init__(self, base, paths, stack):
        self._sources = {"base": base}
        self._paths = dict(paths)
        self._stack = stack

    def __getitem__(self, name):
        if name not in self._sources:
            if name not in self._paths:
                raise ValueError(
                    f"selected recipe requires source {name!r}; provide --source {name}=PATH"
                )
            self._sources[name] = self._stack.enter_context(
                _open_named_source(self._paths[name])
            )
        return self._sources[name]

    def __iter__(self):
        return iter(dict.fromkeys((*self._sources, *self._paths)))

    def __len__(self):
        return len(set(self._sources) | set(self._paths))

    def provenance(self):
        return {
            name: {"path": str(source.path)} for name, source in self._sources.items()
        }


def say(message: str) -> None:
    """Print a status line that names user-chosen paths. A stdout that cannot encode a path (a legacy Windows code
    page) shows it escaped: a message printed after the artifact is committed must never turn the run into a failure."""
    try:
        print(message, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(message.encode(encoding, "backslashreplace").decode(encoding), flush=True)


def _pairs(values, label):
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in result:
            raise ValueError(f"{label} requires unique NAME=PATH entries")
        result[name] = Path(path)
    return result


def refuse_output_collisions(model_out: Path, ngram_out: Path) -> None:
    """The model, its report and the n-gram volume (with the writer's staging name) are four distinct files.

    Checked before conversion: a collision would otherwise show only after the model was written."""
    names = {
        "model": model_out,
        "report": Path(str(model_out) + ".conversion.json"),
        "n-gram volume": ngram_out,
        "n-gram volume staging": ngram_out.with_name(ngram_out.name + ".tmp"),
    }
    seen: dict[str, str] = {}
    for label, path in names.items():
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            raise ValueError(f"the {label} and the {seen[key]} are the same file: {path}")
        seen[key] = label


def _recipe_parts(value: str):
    """Split a FILE[:function] recipe reference.

    Only a colon followed by a bare identifier is the separator; any other colon -
    such as a Windows drive letter, or one inside a POSIX path component - belongs
    to the path."""
    filename, separator, function = value.rpartition(":")
    if not separator or not function.isidentifier():
        return value, "configure"
    return filename, function


def _function(value: str):
    if value in RECIPES:
        return RECIPES[value]
    filename, function = _recipe_parts(value)
    path = Path(filename).resolve()
    spec = importlib.util.spec_from_file_location("infernix_user_recipe", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load recipe file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    result = getattr(module, function)
    if not callable(result):
        raise TypeError(f"{value}: recipe entry must be callable")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="primary checkpoint/config and default resources",
    )
    parser.add_argument(
        "--recipe",
        required=True,
        help="official name or Python file[:function]; defaults to configure in a file",
    )
    parser.add_argument(
        "--override",
        help="Python configuration applied after the selected recipe and proposal",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="named source such as quantized, dflash or dflash2",
    )
    parser.add_argument(
        "--components",
        default="text",
        help="comma-separated text,vision,mtp,dflash,dflash2 (or dspine / dspine2 alone: a DSpine drafter checkpoint); with text, a Qwen3.5 or Qwen4 artifact bundles "
        "the selected drafters (--source dflash2=PATH); dflash2 alone writes a Qwen4 or Inkling 2 DFlash2 "
        "companion artifact (--model: the target checkpoint, its config and tokenizer)",
    )
    parser.add_argument(
        "--graft",
        action="append",
        default=[],
        metavar="COMPONENT=ARTIFACT",
        help="Qwen3.5: copy this drafter (dflash or dflash2) byte for byte from an existing v3 artifact of "
        "the same geometry instead of converting it (not also in --components)",
    )
    parser.add_argument(
        "--refresh",
        metavar="COMPONENTS=ARTIFACT",
        help="convert only these components (comma-separated, e.g. mtp) again and copy every other object of "
        "ARTIFACT byte for byte (tools/convert/refresh.py); give the recipe and options ARTIFACT was converted with. "
        "text takes the copies of its head with it (the proposal head and the 2-bit screens)",
    )
    parser.add_argument(
        "--rebuild-component",
        metavar="COMPONENT=ARTIFACT",
        help="Mistral 5: convert this component again in the formats the recipe and options now give it (--mtp-forms) "
        "and copy every other object of ARTIFACT byte for byte, verified (tools/convert/rebuild.py); give the "
        "recipe and other options ARTIFACT was converted with",
    )
    parser.add_argument(
        "--rebuild-heads", type=Path, metavar="ARTIFACT",
        help="Mistral 5: add or replace the proposal and screens selected by --proposal and --screen-heads. "
        "Copy and verify all other weights, including the MTP banks, from ARTIFACT.",
    )
    parser.add_argument(
        "--mtp-forms",
        metavar="projections=FORMAT,experts=FORMAT",
        help="Mistral 5: the MTP drafter's drafting forms (default projections=q8_g32_fp16,experts=q2_g64_fp16; "
        "projections bf16, nvfp4, q8_g32_fp16, q4_g64_fp16 or q2_g64_fp16; experts bf16, mxfp4_e2m1_g32_e8m0, "
        "q4_g64_fp16 or q2_g64_fp16)",
    )
    parser.add_argument(
        "--resource",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="override a final frontend resource",
    )
    parser.add_argument(
        "--proposal",
        action="store_true",
        help="include the existing indexed proposal head",
    )
    parser.add_argument("--proposal-rows", type=int, default=131072)
    parser.add_argument("--ranking", type=Path, default=DEFAULT_RANKING)
    parser.add_argument(
        "--token-rank",
        type=Path,
        help="Inkling 2: store this rank order of the vocabulary (tools/freq_corpus/build_rank.py) for --lm-head-draft",
    )
    parser.add_argument(
        "--screen-heads",
        action="store_true",
        help="Qwen4 and Mistral 5: add 2-bit screens (q2_g64_fp16) of the LM head and, with --proposal, of the "
        "proposal head, for the screened heads (tools/convert/screen.py); the artifact's last objects",
    )
    parser.add_argument("--name", help="public instance name saved in metadata")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", help="conversion compute device (default: CPU for Muse, CUDA otherwise)")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel CPU weight conversion workers (--device cpu only); each of up to "
        "2 x WORKERS objects in flight is held whole in RAM, within --max-buffered-bytes",
    )
    parser.add_argument(
        "--max-buffered-bytes",
        type=int,
        default=DEFAULT_MAX_BUFFERED_BYTES,
        help="with --workers > 1: at most this many bytes of in-flight objects are buffered "
        "(one larger object still converts, alone); the workers' source reads and temporaries "
        f"come on top (default {DEFAULT_MAX_BUFFERED_BYTES})",
    )
    parser.add_argument("--rows-per-chunk", type=int, default=512)
    parser.add_argument("--max-file-bytes", type=int, default=32_000_000_000)
    parser.add_argument(
        "--ngram-out",
        type=Path,
        help="Qwen4 n-gram volume (default: OUT + '.ngram'); it may live on another drive",
    )
    parser.add_argument(
        "--ngram-reuse",
        type=Path,
        help="Qwen4: bind the artifact to this existing volume of the same checkpoint instead of writing one; "
        "a BF16 volume (tools.flash_next.ngram_bf16) binds the unquantized table, checked against the checkpoint's",
    )
    parser.add_argument(
        "--gguf",
        type=Path,
        action="append",
        default=[],
        metavar="SHARD",
        help="import the weights bit-exactly from these GGUF shards (all of one split model): a Qwen4 "
        "GGUF, or a Qwen3.5 dense qwen35 GGUF (text only); --model then supplies the config, frontend "
        "resources and, for Qwen4 with the mtp component, the MTP head",
    )
    parser.add_argument(
        "--mmproj",
        type=Path,
        help="Qwen4 with --gguf and the vision component: the vision tower from this BF16 mmproj GGUF",
    )
    args = parser.parse_args(argv)
    components = tuple(args.components.split(","))
    if len(components) != len(set(components)):
        raise ValueError("components must not repeat")
    paths = _pairs(args.source, "source")
    if "base" in paths:
        raise ValueError("select the base source with --model")
    overrides = {role: ResourceOverride(path, path.read_bytes())
                 for role, path in _pairs(args.resource, "resource").items()}
    graft_paths = _pairs(args.graft, "graft")
    refreshed = ()
    if args.refresh is not None:
        refreshed_names, separator, refresh_path = args.refresh.partition("=")
        refreshed = tuple(refreshed_names.split(","))
        if not separator or not refresh_path or not all(refreshed) or len(set(refreshed)) != len(refreshed):
            raise ValueError("--refresh requires COMPONENT[,COMPONENT]=ARTIFACT")
        if not set(refreshed) <= set(components):
            raise ValueError("--refresh converts components that --components also names")
        if graft_paths or args.ngram_out is not None:
            raise ValueError("--refresh copies the artifact's grafts and n-gram binding; give no --graft or --ngram-out")
    rebuilt = None
    if args.rebuild_heads is not None:
        if refreshed or args.rebuild_component is not None or args.override or args.recipe != "mistral5_nano":
            raise ValueError("--rebuild-heads requires mistral5_nano without --refresh, --override or --rebuild-component")
        if not (args.proposal or args.screen_heads):
            raise ValueError("--rebuild-heads requires --proposal or --screen-heads")
    if args.rebuild_component is not None:
        rebuilt, separator, rebuild_path = args.rebuild_component.partition("=")
        if not separator or not rebuilt or not rebuild_path or "," in rebuilt:
            raise ValueError("--rebuild-component requires COMPONENT=ARTIFACT (one component)")
        if rebuilt not in components or refreshed:
            raise ValueError("--rebuild-component rebuilds a component --components also names, without --refresh")
    kept = refresh_path if refreshed else rebuild_path if rebuilt is not None else args.rebuild_heads
    if kept is not None:
        # A refresh or a rebuild keeps the artifact's name and converts its few objects one after another.
        if args.name is not None:
            with Artifact(kept) as artifact:
                name = artifact.directory.metadata.get("name")
            if args.name != name:
                raise ValueError(f"--name {args.name}: a refresh or rebuild keeps the artifact's name ({name!r}); leave the option out")
        if args.workers != 1 or args.max_buffered_bytes != DEFAULT_MAX_BUFFERED_BYTES:
            say("--workers and --max-buffered-bytes are not used by a refresh or rebuild: its objects are converted one after another")
    # Do not let the generic source scan arbitrary shard headers when the requested release
    # requires its pinned index. Classify alternate recipes below from their source config.
    muse_recipe = {muse_glimmer.RECIPE: muse_glimmer, muse_glimmer_nvfp4.RECIPE: muse_glimmer_nvfp4}.get(args.recipe)
    muse_assistant = args.recipe == muse_glimmer_assistant.RECIPE
    if (muse_recipe is not None or muse_assistant) and not (args.model / "model.safetensors.index.json").is_file():
        raise ValueError("Muse Glimmer: --model must be the checkpoint directory with its pinned index")
    with ExitStack() as stack:
        base = stack.enter_context(SafetensorsSource(args.model))
        muse = muse_glimmer.is_muse_glimmer(base.config)
        if muse and muse_assistant:
            if (components != ("dflash2",) or set(paths) != {"dflash2"}
                    or not (paths["dflash2"] / "model.safetensors.index.json").is_file()
                    or any((overrides, graft_paths, refreshed, args.override, args.gguf, args.mmproj, args.proposal,
                            args.token_rank, args.screen_heads, args.ngram_out, args.ngram_reuse))):
                raise ValueError("Muse Glimmer assistant: select --components dflash2, --model PINNED_TARGET_DIRECTORY "
                                 "and --source dflash2=PINNED_ASSISTANT_DIRECTORY; no overrides")
        elif muse:
            allowed = {("text",), ("text", "vision"), ("text", "dflash2"), ("text", "vision", "dflash2")}
            # The 8-bit text's vision tower is the NVFP4 release's, so it is a source of its own there.
            named = {"dflash2"} if muse_recipe is muse_glimmer_nvfp4 else {"dflash2", "vision"}
            if muse_recipe is None or components not in allowed or set(paths) != named & set(components) or any((
                overrides, graft_paths, refreshed, args.override, args.gguf, args.mmproj, args.proposal,
                args.token_rank, args.screen_heads, args.ngram_out, args.ngram_reuse,
            )):
                raise ValueError("Muse Glimmer converts its pinned ModelOpt NVFP4 release with "
                                 f"--recipe {muse_glimmer_nvfp4.RECIPE}, or its pinned BF16 release to 8 bits with "
                                 f"--recipe {muse_glimmer.RECIPE}, each with or without its vision tower and drafter "
                                 "(--components text,vision,dflash2 --source dflash2=PINNED_ASSISTANT_DIRECTORY, and in "
                                 "8 bits --source vision=PINNED_NVFP4_DIRECTORY); "
                                 "no other source, no resource, graft, refresh, GGUF, proposal or n-gram overrides")
            if not args.model.is_dir():
                raise ValueError("Muse Glimmer: --model must be the complete pinned checkpoint directory")
        elif muse_recipe is not None or muse_assistant:
            raise ValueError(f"{args.recipe} requires its pinned Muse Glimmer 1.5 30B release")
        if inkling2_loop.is_inkling2_loop(base.config):
            # Inkling2Loop converts from its own checkpoint only (or writes a DFlash2 companion): no GGUF, graft or
            # n-gram options.
            if graft_paths or args.gguf or args.mmproj or args.screen_heads or args.ngram_out or args.ngram_reuse:
                raise ValueError("Inkling2Loop takes no --graft, --gguf, --mmproj, --screen-heads or n-gram options")
            if "dspark" in components and "dspark" not in paths:
                paths["dspark"] = Path(base.root) / "mtp.safetensors"
        sources = SourceInputs(base, paths, stack)
        if dspine.is_dspine(base.config):
            # A DSpine drafter converts from its own checkpoint to a standalone artifact: --components dspine only.
            if components != ("dspine",) or graft_paths or args.gguf or args.mmproj or args.proposal or \
                    args.screen_heads or args.ngram_out or args.ngram_reuse or overrides:
                raise ValueError("a DSpineDraftModel checkpoint converts with --components dspine and no other options")
        if dspine2.is_dspine2(base.config):
            # Tencent's Qwen4 DSpine2 drafter converts from its own checkpoint too: --components dspine2 only.
            if components != ("dspine2",) or graft_paths or args.gguf or args.mmproj or args.proposal or \
                    args.screen_heads or args.ngram_out or args.ngram_reuse or overrides:
                raise ValueError("a Qwen4DSpine2DraftModel checkpoint converts with --components dspine2 and no other "
                                 "options")
        inkling = inkling2_loop.is_inkling2_loop(base.config)
        is_qwen4 = qwen4.is_qwen4(base.config)
        # Mistral 5 (a consolidated Mistral checkpoint: params.json, tekken.json) converts its text component with its
        # MTP drafter and vision tower, the drafter's proposal head and the heads' screens, or refreshes components of
        # an artifact so converted: no companion, GGUF, graft, n-gram or resource options.
        model_root = Path(args.model) if Path(args.model).is_dir() else Path(args.model).parent
        is_mistral5 = mistral5.is_mistral5(model_root)
        if args.rebuild_heads is not None and not is_mistral5:
            raise ValueError("--rebuild-heads requires a Mistral 5 checkpoint")
        if is_mistral5 and ("text" not in components or not set(components) <= set(mistral5.COMPONENTS) or
                            graft_paths or args.gguf or args.mmproj or args.ngram_out or args.ngram_reuse or
                            overrides):
            raise ValueError("a Mistral 5 checkpoint converts --components text[,mtp][,vision] with --proposal, "
                             "--screen-heads, --mtp-forms, --refresh and --rebuild-component and no other options "
                             "so far")
        if (args.mtp_forms is not None or rebuilt is not None) and not is_mistral5:
            raise ValueError("--mtp-forms and --rebuild-component apply to a Mistral 5 checkpoint")
        if args.mtp_forms is not None and "mtp" not in components:
            raise ValueError("--mtp-forms sets the forms of the mtp component, which --components must name")
        # The MTP drafter is the head's only reader. (A ranking must be bound to tekken.json's vocabulary, as every
        # ranking is bound to its artifact's tokenizer: proposal.py refuses the default, which counts Qwen's.)
        if is_mistral5 and args.proposal and "mtp" not in components:
            raise ValueError("Mistral 5's proposal head serves its MTP drafter: convert --components text,mtp")
        companion = "text" not in components and components not in (("dspine",), ("dspine2",))
        if graft_paths and (is_qwen4 or companion or args.gguf):
            raise ValueError("--graft copies a drafter into a Qwen3.5 artifact converted from its checkpoint")
        if set(graft_paths) & (set(components) | set(paths)):
            raise ValueError("a grafted drafter is not also converted (--components) or sourced (--source)")
        grafts = [
            Graft.read(stack.enter_context(Artifact(path)), component)
            for component, path in graft_paths.items()
        ]
        if companion and not (muse and muse_assistant) and (
            components != ("dflash2",)
            or not (is_qwen4 or inkling)
            or args.gguf
            or args.mmproj
            or args.proposal
            or args.screen_heads
            or args.ngram_out
            or args.ngram_reuse
            or overrides
        ):
            raise ValueError(
                "without text, --components dflash2 writes a Qwen4 or Inkling 2 DFlash2 companion: --model "
                "is the target checkpoint and --source dflash2=PATH the drafter; no GGUF, proposal, "
                "n-gram or resource options apply"
            )
        gguf_store = None
        if args.gguf:
            from .sources.gguf_raw import GgufStore

            gguf_store = stack.enter_context(GgufStore(args.gguf))
        mmproj = None
        if args.mmproj is not None:
            if gguf_store is None or not is_qwen4:
                raise ValueError("--mmproj supplies the vision tower of a Qwen4 --gguf import")
            from .sources.gguf import GGUFSource

            mmproj = stack.enter_context(GGUFSource(args.mmproj))
        ngram_out = None
        mtp_forms = None
        if is_mistral5 and "mtp" in components:
            mtp_forms = (mistral5.parse_mtp_forms(args.mtp_forms) if args.mtp_forms is not None else
                         {"projections": mistral5.MTP_PROJECTIONS, "experts": mistral5.MTP_EXPERTS})
        device = args.device or ("cpu" if muse else "cuda")
        if muse:
            if device != "cpu":
                raise ValueError("Muse Glimmer converts on the CPU; use --device cpu")
            report_path = Path(str(args.out) + ".conversion.json")
            if args.out.exists() or report_path.exists():
                raise FileExistsError(f"conversion output already exists: {args.out} or {report_path}")
            require_hard_links(args.out.parent)
            if muse_assistant:
                model, muse_provenance = muse_glimmer_assistant.build_companion(base, sources["dflash2"])
            else:
                muse_recipe.text_config(base.config)
                model, base_provenance = muse_recipe.build_model(base)
                muse_provenance = {"base": base_provenance}
                if "vision" in components and muse_recipe is muse_glimmer_nvfp4:
                    muse_glimmer_vision.add_vision(model, base_provenance, base)
                elif "vision" in components:
                    muse_provenance["vision"] = muse_glimmer_vision.release_record()
                    muse_glimmer_vision.add_vision(model, muse_provenance["vision"], sources["vision"])
                if "dflash2" in components:
                    muse_provenance["dflash2"] = muse_glimmer_assistant.add_drafter(model, base, sources["dflash2"])
        elif components == ("dspine",):
            if not dspine.is_dspine(base.config):
                raise ValueError("--components dspine converts a DSpineDraftModel checkpoint (--model)")
            model = dspine.build_model(base)
        elif components == ("dspine2",):
            if not dspine2.is_dspine2(base.config):
                raise ValueError("--components dspine2 converts a Qwen4DSpine2DraftModel checkpoint (--model)")
            model = dspine2.build_model(base)
        elif is_mistral5:
            model = mistral5.build_model(base, components=components,
                                         packed_mtp=bool(mtp_forms and mtp_forms["experts"] == mistral5.MTP_MXFP4))
        elif inkling and companion:
            model = inkling2_loop.build_dflash2_companion(base, sources["dflash2"])
        elif inkling:
            model = inkling2_loop.build_model(
                base,
                components=components,
                drafter=sources["dspark"] if "dspark" in components else None,
                resource_overrides=overrides,
            )
        elif companion:
            model = qwen4.build_dflash2_companion(base, sources["dflash2"])
        elif is_qwen4:
            # The checkpoint's own table format; a BF16 volume (tools/flash_next/ngram_bf16.py) binds the
            # table as its unquantized rows.
            ngram_format = None
            if args.ngram_reuse is not None:
                ngram_format = qwen4.ngram_volume_format(base, args.ngram_reuse)
                if ngram_format == "bf16_p12":
                    raise ValueError("a BF16 P12 volume replaces a table at run time only (--ngram-volume); bind "
                                     "the BF16 volume it was packed from")
            if gguf_store is not None:
                if ngram_format == "bf16":
                    raise ValueError("a GGUF import binds its own IQ4_NL or Q8_0 volume; give it a BF16 volume at "
                                     "run time with --ngram-volume")
                from . import qwen4_gguf

                model = qwen4_gguf.build_model(
                    base, gguf_store, components=components, resource_overrides=overrides, mmproj=mmproj
                )
                table_of = lambda: qwen4_gguf.GgufNgramTable(gguf_store, model.config["ngram_table"]["rows"])
            else:
                model = qwen4.build_model(
                    base,
                    components=components,
                    resource_overrides=overrides,
                    ngram_format=ngram_format,
                    drafter=sources["dflash2"] if "dflash2" in components else None,
                )
                table_of = lambda: qwen4.ngram_table(base, model.config)
            # The volume id ties the separately placed n-gram volume to this artifact.
            if args.ngram_reuse is not None:
                if args.ngram_out is not None:
                    raise ValueError("--ngram-reuse and --ngram-out are exclusive")
                volume_id = qwen4.read_ngram_volume_id(table_of(), args.ngram_reuse, bf16=ngram_format == "bf16")
                model.config["ngram_table"]["volume_id"] = volume_id.hex()
                ngram_out = None
            elif refreshed:
                # The refreshed artifact keeps the existing components record, n-gram volume id included.
                ngram_out = None
            else:
                ngram_out = args.ngram_out or Path(str(args.out) + ".ngram")
                if ngram_out.exists():
                    raise FileExistsError(f"n-gram volume already exists: {ngram_out}")
                refuse_output_collisions(args.out, ngram_out)
                require_hard_links(ngram_out.parent)
                model.config["ngram_table"]["volume_id"] = os.urandom(16).hex()
        else:
            if args.ngram_out is not None:
                raise ValueError("--ngram-out applies only to Qwen4 sources")
            if args.ngram_reuse is not None:
                raise ValueError("--ngram-reuse applies only to Qwen4 sources")
            if gguf_store is not None:
                from . import qwen3_5_gguf

                model = qwen3_5_gguf.build_model(
                    base, gguf_store, components=components, resource_overrides=overrides
                )
            else:
                companions = {
                    key: sources[key] for key in ("dflash", "dflash2") if key in components
                }
                model = build_model(
                    base,
                    components=components,
                    companions=companions,
                    resource_overrides=overrides,
                    grafted={graft.component: graft.record for graft in grafts},
                )
        recipe = Recipe(model)
        _function(args.recipe)(model, recipe, sources)
        # A Mistral 5 drafter's forms are recorded whether chosen or the starting ones, so a trial variant says what it
        # holds (the recipe assigns the starting forms; --mtp-forms replaces them).
        if args.mtp_forms is not None:
            mistral5.assign_mtp(model, recipe, **mtp_forms)
        if args.proposal:
            ranking_hash = add_official_proposal(recipe, ranking=args.ranking, rows=args.proposal_rows)
        if args.token_rank:
            if args.recipe != "inkling2_mini":
                raise ValueError("--token-rank serves Inkling 2's drafter (recipe inkling2_mini)")
            add_token_rank(recipe, args.token_rank)
        if args.screen_heads:
            # After every other parameter: the copies are the artifact's last objects.
            if not (is_qwen4 or is_mistral5) or gguf_store is not None:
                raise ValueError("--screen-heads screens a Qwen4 or Mistral 5 artifact converted from its checkpoint "
                                 "(not --gguf)")
            add_screen_heads(recipe)
        if args.override:
            _function(args.override)(model, recipe, sources)

        def progress(index, total, job):
            label = job.parameters[0]
            if len(job.parameters) > 1:
                label += f" (+{len(job.parameters)-1})"
            print(
                f"[{index+1}/{total}] {label}: {job.spec.format} {job.spec.shape}",
                flush=True,
            )

        provenance = {
            "converter": "infernix-v3",
            "recipe": args.recipe,
            "sources": sources.provenance(),
        }
        if muse:
            for name, report in muse_provenance.items():
                provenance["sources"][name] = report  # the pinned release and its files' hashes, not where they lie here
        if overrides:
            # Overridden resources change the artifact's behaviour (a chat template, sampling presets): record which
            # file supplied each role and its content, so two builds that differ only there are distinguishable.
            provenance["resource_overrides"] = {
                role: {"path": str(selected.path), "sha256": hashlib.sha256(selected.data).hexdigest(),
                       "embedded_sha256": hashlib.sha256(next(data for key, data in model.resources.items()
                                                             if key.endswith("/" + role))).hexdigest()}
                for role, selected in sorted(overrides.items())
            }
        if gguf_store is not None:
            provenance["gguf"] = [str(path) for path in gguf_store.paths]
        if mmproj is not None:
            provenance["mmproj"] = str(mmproj.path)
        if args.override:
            provenance["override"] = args.override
        if args.proposal:
            provenance["ranking"] = str(args.ranking)
            provenance["ranking_sha256"] = ranking_hash
        if args.token_rank:
            provenance["token_rank"] = args.token_rank.name
        if args.screen_heads:
            provenance["screen_heads"] = {"format": "q2_g64_fp16", "method": "grouped_mse_norm"}
        if mtp_forms is not None:
            provenance["mtp_forms"] = mtp_forms
            provenance["mtp_encoding"] = mistral5.mtp_encoding(mtp_forms)
        if grafts:
            provenance["grafts"] = {graft.component: graft.provenance() for graft in grafts}
        if rebuilt is not None or args.rebuild_heads is not None:
            heads = args.rebuild_heads is not None
            path = args.rebuild_heads if heads else rebuild_path
            existing = stack.enter_context(Artifact(path))
            updates = {}
            if heads:
                updates = {key: provenance[key] for key in ("ranking", "ranking_sha256", "screen_heads") if key in provenance}
            elif rebuilt == "mtp":
                updates = {key: provenance[key] for key in ("mtp_forms", "mtp_encoding")}
            report = rebuild_component(
                model,
                recipe,
                existing,
                args.out,
                component=rebuilt,
                sources=sources.provenance(),
                device=device,
                rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                progress=progress,
                provenance_updates=updates,
            )
            print(f"wrote {args.out}: {rebuilt or 'heads'} rebuilt from {path} ({len(report['rebuild']['objects'])} "
                  f"objects: {report['rebuild']['formats']}), {report['rebuild']['seconds']:.1f}s", flush=True)
            return
        if refreshed:
            existing = stack.enter_context(Artifact(refresh_path))
            report = refresh(
                model,
                recipe,
                existing,
                args.out,
                components=refreshed,
                sources=sources.provenance(),
                device=device,
                rows_per_chunk=args.rows_per_chunk,
                max_file_bytes=args.max_file_bytes,
                progress=progress,
                resource_overrides=overrides,
            )
            say(f"wrote {args.out}: {', '.join(refreshed)} refreshed from {refresh_path} "
                f"({len(report['refresh']['objects'])} objects), {report['refresh']['seconds']:.1f}s")
            return
        # The artifact embeds the volume's id, so it is published only once the volume exists: the volume is
        # written when every object is ready, just before the model's files are published. A failure of
        # either leaves neither behind.
        before_publish = None
        if is_qwen4 and ngram_out is not None:
            table = model.config["ngram_table"]

            def ngram_progress(index, total):
                print(f"[ngram {index+1}/{total}]", flush=True)

            def before_publish():
                qwen4.write_ngram_volume(
                    table_of(),
                    ngram_out,
                    bytes.fromhex(table["volume_id"]),
                    progress=ngram_progress,
                )
                try:
                    say(f"wrote {ngram_out}: {table['blocks']} blocks")
                except BaseException:
                    # convert() gives up only a volume whose hook returned; this one is written and ours.
                    ngram_out.unlink(missing_ok=True)
                    raise

        # convert() calls this only for a volume this run wrote and a model that was not published.
        rollback_publish = (lambda: ngram_out.unlink(missing_ok=True)) if before_publish is not None else None
        report = convert(
            model,
            recipe,
            args.out,
            name=args.name,
            provenance=provenance,
            device=device,
            rows_per_chunk=args.rows_per_chunk,
            workers=args.workers,
            max_buffered_bytes=args.max_buffered_bytes,
            max_file_bytes=args.max_file_bytes,
            progress=progress,
            grafts=grafts,
            before_publish=before_publish,
            rollback_publish=rollback_publish,
            also_writes={ngram_out: model.config["ngram_table"]["file_bytes"]} if before_publish is not None else None,
        )
        volume = (f" (n-gram volume {report['before_publish_seconds']:.1f}s)"
                  if "before_publish_seconds" in report else "")
        say(f"wrote {args.out}: {report['objects']} objects, {len(report['files'])} files, "
            f"{report['seconds']:.1f}s{volume}")


if __name__ == "__main__":
    main()
