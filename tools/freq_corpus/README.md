# Token-frequency rankings

A draft head that holds only a model's most frequent tokens needs a ranking of its vocabulary. This folder measures one
through the public Engine, by the method of the Qwen ranking in `fixtures/ranking` (from NInfer): the model's own most
probable token at every assistant position of a chat corpus, teacher-forced on the corpus's text, counted per stratum
(`en_chat`, `zh_chat`, `other_chat`, `code`, `math`). The Qwen corpus was not published; a ranking belongs to one
tokenizer.

## 1. Prepare a corpus

`prepare_corpus.py` and `extend_corpus.py` need `tokenizers`, `prepare_corpus.py` also NumPy and `pyarrow`.

```powershell
python3.11 tools/freq_corpus/prepare_corpus.py --raw RAW_DIR --tokenizer tokenizer.json --out CORPUS_DIR --train-tokens 12000000
```

`RAW_DIR` holds the parquet shards in one folder per dataset (`allenai__WildChat-1M`, `CohereLabs__aya_dataset`,
`OpenAssistant__oasst2`, `nvidia__OpenCodeInstruct`, `nvidia__OpenMathInstruct-2`, `openai__gsm8k`) and a `MANIFEST.json`
of their revisions and licences. The script writes `train.jsonl`, `heldout.jsonl` (one conversation in ten, by the hash of
its id), `groundtruth.counts.i64` (each token's count in the train split's assistant text: the held-out split, on which a rank
is judged, never breaks its ties) and `corpus.manifest.json`. Budgets
keep NInfer's stratum shares, and a run is deterministic.

## 2. Measure

Build the `infernix_token_ranking` target, then for each split:

```powershell
infernix_token_ranking MODEL.infernix --corpus CORPUS_DIR/train.jsonl --output OUT/ranking.train --vocab V --context 4096
```

`V` is the model's vocabulary size. The tool scores with `ScoreOptions::argmax_only`, which finds each position's top
token on the GPU, and writes `PREFIX.counts.i64` (int64 LE; row 0 the totals, rows 1 to 5 the strata) and
`PREFIX.manifest.json`, both only once the whole corpus was read and at least one position was ranked. It saves
`PREFIX.checkpoint` (one file: the counts, the progress and what they were measured from) every five minutes and
resumes from it when run again; a checkpoint of another artifact, vocabulary, context or corpus prefix is refused, and
a second run on the same `PREFIX` is refused while one holds `PREFIX.lock`. Corpus messages may have the roles `user`,
`assistant`, `system` and `developer`; any other role stops the run.

Where a chat template writes the reasoning block only on the last assistant turn (Qwen3.6's), the tool counts only the
turns that open with it. The earlier turns are history in a form the model never writes, and its top token there is
mostly the end of the turn. On six test conversations this took the Qwen3.6 35B's agreement with the text from 30 % to
77 %, and left the counts of the Qwen3.8 27B, Flash-Next and Inkling 2 unchanged.

The manifest binds measured counts to their bytes with `counts_version` 1, `counts_sha256`,
`counts_rows` and `vocab`. Both the artifact binding step and the converter check the digest and
dimensions. Measure older rankings again if they claim measured evidence but lack these fields.
The conversion report records `ranking_sha256` for the bytes used to select the shortlist.

Bind the counts to the vocabulary they were measured under. `python -m tools.convert --proposal` refuses a ranking
whose manifest records no `vocabulary_fingerprint`, or one that differs from the artifact's final tokenizer:

```powershell
python3.11 -m tools.freq_corpus.bind_ranking --manifest OUT/ranking.train.manifest.json --artifact MODEL.infernix
```

`MODEL.infernix` is the artifact the ranking was measured with: the manifest records it (`measured_from`), another file is
refused, and the fingerprint is that of the tokenizer it holds (FNV-1a 64 over each token id's bytes with their u32
lengths, the rule of the perplexity tool's vocabulary fingerprint), recorded with `vocabulary_evidence: measured`. A
recorded fingerprint is never replaced by another.

A manifest that names no artifact but lists `top_tokens` can be bound with `--tokenizer tokenizer.json` (or
`tekken.json`). Only those tokens are checked, and another vocabulary can agree on them and differ further down, so the
converter then warns that the vocabulary is unverified. One with neither has to be measured again.

The shipped `fixtures/ranking` manifests were bound by their top tokens, so they are unverified in this sense and every
conversion with the default ranking prints the warning. They were bound with the Qwen3.8-27B tokenizer resources (all 128 top tokens agree; the Qwen3.6-27B directory they were
measured from is not available, and the Qwen3.8-27B, Qwen4-35B-A3B and q27 resources give the same fingerprint).

### Mistral 5 Nano assistant text counts

For a Tekken proposal trial, count the observed assistant text of an
existing corpus with the checkpoint's own encoder. This measures corpus
frequencies. The Engine command above measures teacher-forced predictions.
Keep both results in separate directories. Use a prepared train and
held-out split with disjoint first user prompts. Run the count in a
Python 3.11 environment with NumPy and `mistral-common`. It records the
fingerprint of its `tekken.json` in the manifests, so no binding follows.

```powershell
python3.11 -m tools.freq_corpus.tekken_counts --corpus CORPUS_DIR --tokenizer tekken.json --out OUT
```

Each assistant message is encoded independently without BOS, EOS or chat
markers. Counts use the same six rows as the Engine tool. Pass only
`OUT/ranking.train.counts.i64` to the converter with `--proposal --ranking`.
Use the held-out counts only to measure coverage. The converter reserves
all special token IDs even if they have zero observations.

## 3. Build the rank order

```powershell
python3.11 tools/freq_corpus/build_rank.py --train OUT/ranking.train.counts.i64 --heldout OUT/ranking.heldout.counts.i64 --groundtruth CORPUS_DIR/groundtruth.counts.i64 --tokenizer tokenizer.json --out OUT
```

Each stratum's counts become frequencies, mixed with more weight on English and code (English 50 %, Chinese 20 %, code
15 %, other languages 12 %, maths 3 %). Tokens are ordered by that mix, then by their train-text counts, then by id, with
the tokenizer's special tokens first (those of `tokenizer.json` and of the `tokenizer_config.json` beside it, as the
converter reads them). `--train` takes several counts files, so `extend_corpus.py` can add a stratum to a
finished measurement. The script writes `rank.order.i32` and `coverage.report.json`, the share of the held-out split's
positions each shortlist length holds. On Inkling 2, `python -m tools.convert --token-rank rank.order.i32` stores the order for
`--lm-head-draft`.
