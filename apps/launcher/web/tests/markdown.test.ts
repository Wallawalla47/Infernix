// How the chat reads a reply's dollars (lib/markdown.ts), through the parser the page uses: prices and shell variables
// stay text, maths stays maths, and code and links are left alone (IC-D220). Run by `npm test` (scripts/test.mjs).
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";

import { normalizeMath, REMARK_PLUGINS } from "@/lib/markdown";

export function run(): string[] {
  const failures: string[] = [];
  const html = (text: string) =>
    renderToStaticMarkup(createElement(ReactMarkdown, { remarkPlugins: REMARK_PLUGINS }, normalizeMath(text)));
  /** The maths the parser made of `text`: inline spans by their source, display blocks prefixed with "block:". */
  const maths = (text: string) =>
    [...html(text).matchAll(/<code class="language-math math-(inline|display)">([\s\S]*?)<\/code>/g)].map((found) =>
      found[1] === "inline" ? found[2] : `block:${found[2]}`,
    );
  const expect = (text: string, expected: string[], shown?: string) => {
    const got = maths(text);
    if (JSON.stringify(got) !== JSON.stringify(expected)) {
      failures.push(`${JSON.stringify(text)}: maths ${JSON.stringify(got)} instead of ${JSON.stringify(expected)}`);
    }
    if (shown !== undefined && !html(text).includes(shown)) failures.push(`${JSON.stringify(text)}: ${html(text)} lacks ${JSON.stringify(shown)}`);
  };

  // The five sentences of the audit.
  expect("It costs $5, or $10 for two.", [], "It costs $5, or $10 for two.");
  expect("Plan A is $20/month. Plan B is $50/month.", [], "Plan A is $20/month. Plan B is $50/month.");
  expect("Set $HOME and then $PATH.", [], "Set $HOME and then $PATH.");
  expect("Only $5 here.", [], "Only $5 here.");
  expect("Inline $x^2$ maths.", ["x^2"]);

  // `<br>` in a table cell is a line break, other HTML stays text, and code keeps the tag.
  expect("| a |\n|---|\n| one<br>two<br/>three |", [], "one<br/>\ntwo<br/>\nthree");
  expect("A <b>bold</b> word.", [], "&lt;b&gt;bold&lt;/b&gt;");
  expect("`<br>`", [], "<code>&lt;br&gt;</code>");

  // More of the rule.
  expect("Between $5-$10 a day.", [], "$5-$10");
  expect("A $ x$ and a $x $ are text.", [], "A $ x$ and a $x $ are text.");
  expect("$5 for $x$ and $y$.", ["x", "y"], "$5 for ");
  expect("**$5** and $a+b$.", ["a+b"], "<strong>$5</strong>");
  expect("A sum $a +\nb$ over two lines.", ["a +\nb"]);
  expect("A dollar in maths: $\\$5$.", ["\\$5"]);
  expect("An escaped \\$x$ is text.", [], "An escaped $x$ is text.");
  expect("| $1 | $x$ |\n| - | - |\n| $2 | 3 |", ["x"], "$2");

  // Two dollars and LaTeX's own brackets.
  expect("Inline $$x^2$$ maths.", ["x^2"]);
  expect("$$x^2$$", ["x^2"]);
  expect("$$\nx^2\n$$", ["block:x^2"]);
  expect("Brackets \\( x^2 \\) and \\(n\\)2.", ["x^2", "n"]);
  expect("\\[ y = 1 \\]", ["block:y = 1"]);

  // Code and links are untouched.
  expect("Run `echo $HOME $PATH`.", [], "<code>echo $HOME $PATH</code>");
  expect("Run ``echo `$a` $b`` now.", [], "<code>echo `$a` $b</code>");
  expect("```sh\necho $a $b\n```", [], "echo $a $b");
  expect("Text:\n\n    echo $5 and $10\n", [], "echo $5 and $10");
  expect("[a $1](https://example.com/?q=$a) and $x$.", ["x"], 'href="https://example.com/?q=$a"');
  expect("See https://example.com/$a for $5.", [], 'href="https://example.com/$a"');
  return failures;
}
