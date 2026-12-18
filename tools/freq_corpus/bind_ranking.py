"""Record the vocabulary a token ranking was measured under in its manifest (RX-746).

    python -m tools.freq_corpus.bind_ranking --manifest PREFIX.manifest.json --tokenizer tokenizer.json

The converter (``--proposal``) refuses a ranking whose manifest records no ``vocabulary_fingerprint``, or one that differs
from the artifact's final tokenizer (tools/convert/proposal.py vocabulary_fingerprint). A manifest's ``top_tokens`` (id,
spelling) must already read the same under this tokenizer; otherwise it is another vocabulary and nothing is written.
``tokenizer_config.json`` is read beside ``tokenizer.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.convert.proposal import vocabulary_fingerprint, vocabulary_spellings  # noqa: E402


def bind(manifest: Path, tokenizer: Path) -> str:
    record = json.loads(manifest.read_text(encoding="utf-8"))
    config_path = tokenizer.with_name("tokenizer_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    tokenizer_json = json.loads(tokenizer.read_text(encoding="utf-8"))
    spellings = vocabulary_spellings(tokenizer_json, config)
    for entry in record.get("top_tokens", []):
        index = entry["id"]
        if index >= len(spellings) or spellings[index].decode("utf-8", errors="replace") != entry["token"]:
            raise ValueError(f"{manifest}: top token {index} ({entry['token']!r}) is not this tokenizer's spelling")
    fingerprint = vocabulary_fingerprint(tokenizer_json, config)
    record["vocabulary_fingerprint"] = fingerprint
    manifest.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return fingerprint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    print(bind(args.manifest, args.tokenizer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
