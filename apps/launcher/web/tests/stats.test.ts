// The dashboard's decode dial (lib/stats.ts decodeReading): one measure, tokens over decode time, whether it is live or not.
// Run by `npm test` (scripts/test.mjs).
import type { MetricsSnapshot } from "@/lib/api-types";
import { decodeReading } from "@/lib/stats";

function snapshot(live: Partial<MetricsSnapshot["live"]>): MetricsSnapshot {
  return {
    live: { state: "generating", tok_s: 292, tok_s_mean: 292, ...live },
    session_stats: { recent_window: 10, recent: { decode_tok_s: 422 }, session: { decode_tok_s: 546 } },
  } as unknown as MetricsSnapshot;
}

export function run(): string[] {
  const failures: string[] = [];
  const check = (what: string, live: Partial<MetricsSnapshot["live"]>, expected: ReturnType<typeof decodeReading>) => {
    const actual = decodeReading(snapshot(live));
    if (JSON.stringify(actual) !== JSON.stringify(expected)) failures.push(`${what}: ${JSON.stringify(actual)}`);
  };
  const recent = { value: 422, live: false, withPrompts: null };
  check("live: decode time, not the whole interval", { decode_tok_s: 430 }, { value: 430, live: true, withPrompts: 292 });
  check("still live beside a prompt being read", { state: "reading", decode_tok_s: 430 }, { value: 430, live: true, withPrompts: 292 });
  check("nothing decoded in the interval", { state: "reading", decode_tok_s: null, tok_s_mean: 0 }, recent);
  check("a server that does not report it", {}, recent);
  return failures;
}
