// How the chat reads a reply's Markdown: GFM and LaTeX. Dollars are maths only by Pandoc's rule, so that prices and
// shell variables stay text: the opening `$` has no space right after it; the closing one, the next `$` that is not
// escaped, has no space right before it and no digit right after it. Two or more dollars are remark-math's. The rule is
// part of the parser (a micromark construct), so code and escaped dollars are what they are without it; maths never
// holds a URL, so two dollars do not take the link between them either.

import type { Options } from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

// The parts of micromark's tokenizer this construct uses. Its codes: null at the end, below -2 a line ending, -2 and -1
// the parts of a tab, 32 a space.
type State = (code: number | null) => State | undefined;
interface Effects {
  enter: (type: string) => unknown;
  exit: (type: string) => unknown;
  consume: (code: number | null) => void;
}
interface Context {
  events: [string, { type: string }][];
}

const DOLLAR = 36;
const BACKSLASH = 92;
const SLASH = 47;
const COLON = 58;
const isLineEnding = (code: number | null): boolean => code !== null && code < -2;
const isSpace = (code: number | null): boolean => code !== null && (code < 0 || code === 32);

function tokenizeDollarMath(effects: Effects, ok: State, nok: State): State {
  // The code before the one being read: a closing dollar after a space closes nothing.
  let last: number | null = DOLLAR;
  let before: number | null = DOLLAR; // and the one before that, to see the :// of a URL
  const start: State = (code) => {
    effects.enter("mathText");
    effects.enter("mathTextSequence");
    effects.consume(code);
    effects.exit("mathTextSequence");
    return open;
  };
  // `$$` is remark-math's, and a space right after the dollar opens nothing.
  const open: State = (code) => (code === null || code === DOLLAR || isSpace(code) ? nok(code) : between(code));
  const between: State = (code) => {
    if (code === null) return nok(code);
    if (code === DOLLAR) {
      if (isSpace(last)) return nok(code);
      effects.enter("mathTextSequence");
      effects.consume(code);
      effects.exit("mathTextSequence");
      return after;
    }
    if (isLineEnding(code)) {
      last = code;
      effects.enter("lineEnding");
      effects.consume(code);
      effects.exit("lineEnding");
      return between;
    }
    effects.enter("mathTextData");
    return data(code);
  };
  const data: State = (code) => {
    if (code === null || code === DOLLAR || isLineEnding(code)) {
      effects.exit("mathTextData");
      return between(code);
    }
    if (code === SLASH && last === SLASH && before === COLON) return nok(code);
    before = last;
    last = code;
    effects.consume(code);
    return code === BACKSLASH ? escaped : data;
  };
  // `\$` inside maths is a dollar of it, not its end.
  const escaped: State = (code) => {
    if (code === null || isLineEnding(code)) return data(code);
    last = code;
    effects.consume(code);
    return data;
  };
  const after: State = (code) => {
    if (code !== null && code >= 48 && code <= 57) return nok(code);
    effects.exit("mathText");
    return ok(code);
  };
  return start;
}

const dollarMath = {
  name: "dollarMath",
  tokenize(effects: Effects, ok: State, nok: State): State {
    return tokenizeDollarMath(effects, ok, nok);
  },
  // Not in the middle of a run of dollars.
  previous(this: Context, code: number | null): boolean {
    return code !== DOLLAR || this.events[this.events.length - 1][1].type === "characterEscape";
  },
};

/** remark plugin: maths between single dollars, by Pandoc's rule. */
function remarkDollarMath(this: { data: () => object }): void {
  const data = this.data() as { micromarkExtensions?: unknown[] };
  (data.micromarkExtensions ??= []).push({ text: { [DOLLAR]: dollarMath } });
}

/** Models write `<br>` inside table cells, where Markdown has no line break. Exactly that tag becomes one; any other HTML stays text. */
function remarkBreakTag() {
  interface Node {
    type: string;
    value?: string;
    children?: Node[];
  }
  const walk = (node: Node): void => {
    for (const child of node.children ?? []) {
      if (child.type === "html" && /^<br\s*\/?>$/i.test(child.value ?? "")) {
        child.type = "break";
        delete child.value;
      } else {
        walk(child);
      }
    }
  };
  return (tree: Node): void => walk(tree);
}

export const REMARK_PLUGINS: NonNullable<Options["remarkPlugins"]> = [
  remarkBreakTag,
  remarkGfm,
  [remarkMath, { singleDollarTextMath: false }],
  remarkDollarMath,
];

// Code spans and fences (an unterminated fence runs to the end, as while it streams).
const CODE_SPANS = /(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]+`)/g;

/** Models also write LaTeX as \[...\] and \(...\), which remark-math does not read: rewrite them
 * as $$...$$ outside code (inline maths with two dollars, which the single dollar's rule does not concern). */
export function normalizeMath(text: string): string {
  if (!text.includes("\\[") && !text.includes("\\(")) return text;
  return text
    .split(CODE_SPANS)
    .map((part, index) =>
      index % 2 === 1
        ? part
        : part
            .replace(/\\\[([\s\S]+?)\\\]/g, (_match: string, math: string) => `\n$$\n${math.trim()}\n$$\n`)
            .replace(/\\\(([\s\S]+?)\\\)/g, (_match: string, math: string) => `$$${math.trim()}$$`),
    )
    .join("");
}
