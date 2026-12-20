"""Freeze independently authored, text-only Muse quality prompts before scoring."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

from dense_quality_gate import (
    BOS, CONTEXT, HARM, PLAN_SCHEMA, SEMANTICS, TOKENIZER_SHA, VOCAB,
    ContractError, demand, ids_sha, read_json, sha, validate_plan, write_json,
)

SUITE_SCHEMA = "muse-held-out-prompt-suite.v1"
SHORT = (
    ("mangroves", "science",
     "Field journal, coastal survey: A mangrove root reaches into brackish water without exposing its leaves to the tide. "
     "Seedlings on the mudflat survive repeated flooding when oxygen can still reach the roots between high tides. "
     "To separate a salinity effect from a shading effect, the observers record both variables at each flagged plot, return "
     "at the same hour, and compare new leaf growth rather than plant height alone."),
    ("parser", "code",
     "The parser reads a header before touching the payload. It rejects a missing checksum, then validates that the length "
     "does not exceed the bytes still in the input. A useful unit test feeds exactly one byte less than the header claims. "
     "The expected result is not an empty payload but a failure that leaves the cursor unchanged. This makes retrying the "
     "same buffer safe when the network finally provides the last byte."),
    ("station", "narrative",
     "At the station just after dawn, Amira found the old bench had been repainted. The colour was lighter than she remembered, "
     "and the wet varnish shone in the gap between two posters. She put the blue envelope back in her bag. A train arrived on "
     "the opposite platform without stopping, and the only trace it left was a small wave rolling along the puddles."),
    ("espanol", "multilingual",
     "El encargado de la biblioteca anotó en su cuaderno que la llave del depósito volvía a fallar cuando llovía. "
     "No quiso cambiar la cerradura antes de revisar el marco de la puerta. Al levantar la alfombra descubrió una pequeña "
     "grieta en el suelo. La humedad había hinchado la madera, de modo que la bisagra inferior rozaba el marco."),
    ("japonais", "multilingual",
     "雨の午後、図書館の窓から小さな公園が見えた。子どもたちは水たまりを避けながら石の橋を渡っていた。"
     "閉館の知らせが流れると、係員は机に残された地図を折りたたんだ。地図の裏には古い住所が鉛筆で書かれていた。"
     "その道は今では別の名前になっているが、橋の位置はほとんど変わっていない。"),
    ("intervals", "mathematics",
     "For the interval [3, 11], the midpoint is 7. If the left endpoint moves up by two while the right endpoint stays fixed, "
     "the new centre is 8 and its width is 6. This example distinguishes the shift in the midpoint from the change in width. "
     "Using half-open intervals prevents two adjacent buckets from counting their shared endpoint twice."),
    ("minutes", "structured",
     "Workshop notes\nOwner: Priya\nAction: reconcile the asset list with the sign-out sheet.\nConstraint: preserve the old asset "
     "numbers in the history column.\nDue: after the Friday inventory check.\nOpen item: confirm whether the spare filter belongs "
     "to the upstairs cabinet or the shelves in the loading area.\nDecision: wait for the signed receipt before closing the action."),
    ("grammar", "editing",
     "The first draft used three different names for the same reporting period. The editor marked all three, then chose the "
     "wording already printed on the invoice. She left the dates alone because they refer to a range rather than a deadline. "
     "A short example at the end shows what to enter when work began last month and ended this month."),
)

def surveys(i: int) -> str:
    habitat = ("seagrass channel","mudflat","headland","tidal lagoon","sandbar")[i%5]
    focus = ("Dissolved oxygen fell between transects.","A second observer counted the smallest leaves.",
             "A spotlight was not needed before sunset.","Only the upstream marker could be read.",
             "One sample vial was replaced before transport.")[i%5]
    return (f"Transect {17+i:03d}, habitat {habitat}. Station code Q{(11*i+7)%193:03d}. "
            f"The wading depth was {24+(i*17)%103} cm and the second water reading was {13+(i*7)%16} degrees. "
            f"{focus} Compare this note with the preceding transect before changing the seasonal average. "
            f"Two unlabeled tools were brought back under kit number {(i*97+41)%631}.\n")

def archive(i: int) -> str:
    room = ("west stairwell","east gallery","binding room","service landing","entrance hall")[i%5]
    clue = ("A library card was taped under its edge.","The number was crossed out with green ink.",
            "A folded tram timetable had caught in the hinge.","The carpenter had carved a triangle near the lock.",
            "The same handwriting appeared in the receipt folder.")[i%5]
    return (f"At page {i+41} of the caretaker's notebook, the conversation moved to the {room}. "
            f"The attendant brought key {3+(i*5)%29} and a red lamp. {clue} "
            f"Everyone agreed not to remove it before the photographer arrived. A visitor called from the courtyard "
            f"with a question about a shelf numbered {(41*i+27)%212}.\n")

def schedules(i: int) -> str:
    route = ("Orchard","Marsh","Slate","Willow","Bayside","Market")[i%6]
    status = ("loading","inspected","awaiting handover","recount due","ready for collection")[i%5]
    minute = 240+i*13
    return (f"| {i+901} | {route} | {(minute//60)%24:02d}:{minute%60:02d} | {i*19%115+8} pieces | {status} |\n"
            f"Dispatch note {i+801}: {route} uses door {1+i*3%12}; use a signed transfer instead of rewriting "
            f"the last status. Intermediate carton group {600+i*11%373} belongs to the current entry, not the preceding one.\n")

def proofs(i: int) -> str:
    a,b = 3+(i*17)%53, 11+(i*23)%91
    return (f"Worksheet {i+111}. Use a = {a} and b = {b}. The inclusive range from a to a+b contains one "
            f"more endpoint than the half-open range, even when a exceeds b. The value of a+b is {a+b}. "
            f"In Python write `range({a}, {a+b})` for the half-open example, and count before checking the boundary. "
            f"A separate check repeats the operation with an empty interval.\n")

LONG = (
    ("coast-record", "science", "Log of a marine field station, entered in arrival order.\n", surveys),
    ("museum-record", "narrative", "Transcript of a museum caretaker's field notebook.\n", archive),
    ("cargo-record", "structured", "Fictional table of regional deliveries. The columns are tracking number, route, time, quantity, state.\n",
     schedules),
    ("problem-record", "mathematics", "Independent exercise-bank editorial records. Work from the expressions before looking at the index.\n",
     proofs),
)

def selected(n: int, long: bool) -> list[int]:
    count = 18 if long else 16
    base = {1 + i*(n-2)//(count-1) for i in range(count)}
    if long:
        base |= {2033,2047,2048,2049,2050,2065}
    return sorted(base)


def cases(encode: Callable[[str], list[int]]) -> list[dict]:
    def make(name: str, domain: str, ids: list[int], long: bool) -> dict:
        demand(24 <= len(ids) <= CONTEXT and ids[0] == BOS and ids.count(BOS) == 1 and
               all(type(x) is int and 0 <= x < VOCAB for x in ids), f"{name}: unexpected tokenization")
        return {"case":name,"domain":domain,"stratum":"window-crossing" if long else "short",
                "ids":ids,"ids_sha256":ids_sha(ids),"teacher_indices":selected(len(ids),long)}
    result = [make(name,domain,[BOS,*encode(text)],False) for name,domain,text in SHORT]
    for name,domain,intro,line in LONG:
        body = intro + "".join(line(i) for i in range(96))
        tokens = [BOS,*encode(body)]
        demand(len(tokens) >= 2368, f"{name}: long authored prompt unexpectedly short")
        # Predeclare the prefix before observing scores; exact absolute positions remain identical.
        result.append(make(name,domain,tokens[:2368],True))
    return result


def freeze_suite(tokenizer: Path, output: Path) -> None:
    from tokenizers import Tokenizer
    demand(sha(tokenizer) == TOKENIZER_SHA,"tokenizer bytes differ from the official Muse release")
    tok = Tokenizer.from_file(str(tokenizer))
    if not hasattr(tok,"encode") and hasattr(tok,"compile"):
        tok = tok.compile()
    prepared = cases(lambda text: list(tok.encode(text,add_special_tokens=False).ids))
    write_json(output,{"schema":SUITE_SCHEMA,"semantics":SEMANTICS,"cases":prepared,
                       "suite_origin":"12 separately authored text/record-generation cases held out from route tuning"})


def freeze_plan(suite: Path, roles: Path, output: Path, seed: int, draws: int, native_build: Path | None = None) -> list[dict]:
    source = read_json(suite)
    demand(isinstance(source,dict) and source.get("schema") == SUITE_SCHEMA and
           source.get("semantics") == SEMANTICS,"not a frozen Muse suite")
    plan = {"schema":PLAN_SCHEMA,"semantics":SEMANTICS,"purpose":"held-out-quality-not-tuning",
            "suite_sha256":sha(suite),"bootstrap_seed":seed,"bootstrap_draws":draws,"familywise_alpha":.05,
            "safety_margins":dict.fromkeys(HARM,0.0),"cases":source["cases"],"roles":read_json(roles)}
    if native_build is not None:
        plan["native_build"] = read_json(native_build)
    rows = validate_plan(plan)
    write_json(output,plan)
    return rows


def exporter_cases(plan_file: Path, out: Path) -> None:
    """Case records for dedicated dense engine exporter; none require online calls."""
    plan = read_json(plan_file)
    validate_plan(plan)
    out.mkdir(exist_ok=False)
    for case in plan["cases"]:
        write_json(out/(case["case"]+".json"),{
            "token_ids":case["ids"], "query_positions":[t-1 for t in case["teacher_indices"]],
            "candidates":[], "top_k":1,
        })


def cli() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    suite=sub.add_parser("tokenize")
    suite.add_argument("--tokenizer",required=True,type=Path)
    suite.add_argument("--out",required=True,type=Path)
    freeze=sub.add_parser("freeze")
    for name in ("suite","roles","out"):
        freeze.add_argument("--"+name,required=True,type=Path)
    freeze.add_argument("--native-build",type=Path)
    freeze.add_argument("--seed",default=20261220,type=int)
    freeze.add_argument("--draws",default=10000,type=int)
    export=sub.add_parser("export-cases")
    export.add_argument("--plan",required=True,type=Path)
    export.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    try:
        if args.mode == "tokenize":
            freeze_suite(args.tokenizer,args.out)
            print(sha(args.out))
        elif args.mode == "freeze":
            rows=freeze_plan(args.suite,args.roles,args.out,args.seed,args.draws,args.native_build)
            print(f"{sha(args.out)}  ({len(rows)} matched rows)")
        else:
            exporter_cases(args.plan,args.out)
        return 0
    except (ContractError,OSError,ValueError) as exc:
        print(f"BLOCKED: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
