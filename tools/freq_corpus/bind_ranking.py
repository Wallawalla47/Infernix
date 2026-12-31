"""Record the vocabulary a token ranking was measured under in its manifest (RX-746).

    python -m tools.freq_corpus.bind_ranking --manifest PREFIX.manifest.json --artifact MODEL.infernix
    python -m tools.freq_corpus.bind_ranking --manifest PREFIX.manifest.json --tokenizer tokenizer.json

The converter (``--proposal``) refuses a ranking whose manifest records no ``vocabulary_fingerprint``, or one that differs
from the artifact's final tokenizer (tools/convert/proposal.py vocabulary_fingerprint). A fingerprint already recorded is
never replaced: another vocabulary is refused and nothing is written.

``--artifact`` names the artifact ``infernix_token_ranking`` measured with, checked against the manifest's
``measured_from`` (size and the hash of its first MiB), and takes the tokenizer it holds: the counts' own vocabulary,
recorded as ``vocabulary_evidence: measured``. ``tekken_counts`` records the same itself.

``--tokenizer`` is for a manifest that does not say which artifact made it: its ``top_tokens`` (id, spelling) must read
the same under this tokenizer. Two vocabularies can agree on those and differ further down, so the evidence is recorded
as ``top_tokens`` and the converter warns that it is unverified. ``tokenizer_config.json`` is read beside
``tokenizer.json``; a Mistral 5 ``tekken.json`` is read alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.artifact.reader import Artifact  # noqa: E402
from tools.convert.proposal import (  # noqa: E402
    MEASURED,
    is_tekken,
    model_vocabulary_fingerprint,
    verify_counts,
    vocabulary_spellings,
)
from tools.convert.vocabulary import fingerprint, tekken_vocabulary_spellings  # noqa: E402
from tools.file_set import FileSet  # noqa: E402

SAMPLED = "top_tokens"


def _record(manifest: Path, record: dict, vocabulary: str, evidence: str) -> str:
    existing = record.get("vocabulary_fingerprint")
    if existing is not None and existing != vocabulary:
        raise ValueError(f"{manifest}: already records vocabulary {existing}, not this tokenizer's {vocabulary}: the "
                         "counts were made under another vocabulary")
    if existing is None or (evidence == MEASURED and record.get("vocabulary_evidence") != MEASURED):
        record.update(vocabulary_fingerprint=vocabulary, vocabulary_evidence=evidence)
        with FileSet() as files:
            files.stage(manifest).write_text(
                json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
            files.publish()
    return vocabulary


def _head_hash(path: Path) -> str:
    """infernix_token_ranking's ``artifact_head_hash``: FNV-1a 64 of the first MiB."""
    with path.open("rb") as stream:
        head = stream.read(1 << 20)
    value = 14695981039346656037
    for byte in head:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def bind_artifact(manifest: Path, artifact: Path) -> str:
    """The vocabulary of the artifact the counts were made with."""
    record = json.loads(manifest.read_text(encoding="utf-8"))
    source = record.get("measured_from")
    if not isinstance(source, dict):
        raise ValueError(f"{manifest}: does not record the artifact it was measured from, so none can be checked; bind it "
                         "with --tokenizer (unverified) or measure it again")
    if (source.get("artifact_bytes"), source.get("artifact_head_hash")) != (artifact.stat().st_size, _head_hash(artifact)):
        raise ValueError(f"{manifest}: measured from another file than {artifact} ({source.get('artifact')}, "
                         f"{source.get('artifact_bytes')} bytes)")
    vocab = record.get("vocab")
    if not isinstance(vocab, int) or vocab <= 0:
        raise ValueError(f"{manifest}: ranking has no valid vocabulary dimension")
    verify_counts(record, manifest.with_name(manifest.name.removesuffix(".manifest.json") + ".counts.i64").read_bytes(), vocab)
    with Artifact(artifact) as opened:
        resources = {key: opened.read_object(key) for key in (
            "resource/text/tekken.json", "resource/text/tokenizer.json", "resource/text/tokenizer_config.json")
            if key in opened.by_id}
    return _record(manifest, record, model_vocabulary_fingerprint(SimpleNamespace(resources=resources)), MEASURED)


def bind(manifest: Path, tokenizer: Path) -> str:
    """A vocabulary that agrees with the manifest's most frequent tokens."""
    record = json.loads(manifest.read_text(encoding="utf-8"))
    tokenizer_json = json.loads(tokenizer.read_text(encoding="utf-8"))
    if is_tekken(tokenizer_json):  # Mistral 5's tekken.json carries its whole vocabulary
        spellings = tekken_vocabulary_spellings(tokenizer_json)
    else:
        config_path = tokenizer.with_name("tokenizer_config.json")
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        spellings = vocabulary_spellings(tokenizer_json, config)
    if record.get("vocabulary_fingerprint") is None and not record.get("top_tokens"):
        raise ValueError(f"{manifest}: lists no top_tokens, so nothing ties its counts to a tokenizer; bind it with "
                         "--artifact, the artifact it was measured from")
    for entry in record.get("top_tokens", []):
        index = entry["id"]
        if index >= len(spellings) or spellings[index].decode("utf-8", errors="replace") != entry["token"]:
            raise ValueError(f"{manifest}: top token {index} ({entry['token']!r}) is not this tokenizer's spelling")
    return _record(manifest, record, fingerprint(spellings), SAMPLED)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--artifact", type=Path, help="the artifact infernix_token_ranking measured with")
    source.add_argument("--tokenizer", type=Path, help="a tokenizer.json or tekken.json, for a manifest that names no "
                                                       "artifact: checked on its top tokens only")
    args = parser.parse_args()
    print(bind_artifact(args.manifest, args.artifact) if args.artifact else bind(args.manifest, args.tokenizer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
