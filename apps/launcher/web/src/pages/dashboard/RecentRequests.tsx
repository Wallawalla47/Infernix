import { History } from "lucide-react";
import { useMemo, type ComponentProps } from "react";

import { Badge } from "@/components/ui/badge";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Hint } from "@/components/ui/tooltip";
import type { MetricsRequestRow, MetricsSnapshot } from "@/lib/api-types";
import { useLive } from "@/lib/events";
import { formatClock, formatCount, formatMs, formatRatio, formatTokS } from "@/lib/format";
import { cn } from "@/lib/utils";

type AblationMode = NonNullable<MetricsSnapshot["engine"]["ablation"]>;

// The table's cells 8 px apart, not the default 12: its twelve columns (the Ablation column under a gated sidecar, or
// the Experts column of an offloaded-expert model) fit the card at a 1,600 px window.
function Head({ className, ...props }: ComponentProps<typeof TableHead>) {
  return <TableHead className={cn("px-2", className)} {...props} />;
}

function Cell({ className, ...props }: ComponentProps<typeof TableCell>) {
  return <TableCell className={cn("px-2", className)} {...props} />;
}

// infernix-serve's protocol names (its request log's, docs/serving.md).
const PROTOCOL: Record<string, string> = {
  openai_chat_completions: "Chat",
  openai_responses: "Responses",
  anthropic_messages: "Messages",
  decide: "Decide",
};

// infernix-serve's finish reasons: a stop token or string, the output limit, the context's capacity; failed and
// cancelled for a request that did not complete.
function FinishBadge({ finish }: { finish: string }) {
  if (finish === "failed") return <Badge variant="destructive">failed</Badge>;
  if (finish === "cancelled") return <Badge variant="muted">cancelled</Badge>;
  if (finish === "output_limit") return <Badge variant="accent">output limit</Badge>;
  if (finish === "context_capacity") return <Badge variant="accent">context full</Badge>;
  if (finish === "stop_token" || finish === "stop_string") return <Badge variant="outline">stop</Badge>;
  return <Badge variant="outline">{finish}</Badge>;
}

function drafts(row: MetricsRequestRow): string {
  if (row.drafts_offered <= 0) return "—";
  return formatRatio(row.drafts_accepted / row.drafts_offered, 0);
}

function gateScore(score: number | null, threshold: number): string {
  const shown = (value: number) => value.toLocaleString("en-US", { maximumFractionDigits: 2 });
  return score === null ? `no finite score (threshold ${shown(threshold)})` : `score ${shown(score)}, threshold ${shown(threshold)}`;
}

/** --dynamic-ablation on: whether the gate sent the request to the sidecar's cut, with its reading in a hint. (With the
 * sidecar always on every request is cut, which the card's badge says, so the column is not shown.) */
function CutCell({ row }: { row: MetricsRequestRow }) {
  const gate = row.ablation_gate ?? null;
  if (row.ablated) {
    const hint = gate
      ? `Selected by the gate · ${gateScore(gate.score, gate.threshold)}, ${
          gate.turn !== null ? `user turn ${gate.turn + 1}` : "turn unavailable"
        }.`
      : "Selected by the gate.";
    return (
      <Hint label={hint}>
        <Badge variant="accent" className="cursor-default" tabIndex={0}>
          applied
        </Badge>
      </Hint>
    );
  }
  const hint = gate
    ? `Not selected: the model ran unchanged · ${gateScore(gate.score, gate.threshold)}.`
    : "The model ran unchanged: the gate did not read this prompt (raw tokens, no user message, or it ended first).";
  return (
    <Hint label={hint}>
      <span className="cursor-default text-muted-foreground" tabIndex={0}>
        not applied
      </span>
    </Hint>
  );
}

/** Prompt tokens the model computed, not from the prefix cache; a gated cut's two passes in a hint. */
function FilledCell({ row }: { row: MetricsRequestRow }) {
  const filled = row.prefilled_tokens;
  const gate = row.ablation_gate ?? null;
  if (filled === undefined) return <>—</>;
  if (gate?.cut && gate.stock_prefill_tokens > 0) {
    return (
      <Hint
        label={`${formatCount(gate.stock_prefill_tokens)} on the unchanged model up to the gate, then ${formatCount(
          gate.cut_prefill_tokens,
        )} again with the LoRA or cut applied`}
      >
        <span className="cursor-default underline decoration-dotted underline-offset-2" tabIndex={0}>
          {formatCount(filled)}
        </span>
      </Hint>
    );
  }
  return <>{formatCount(filled)}</>;
}

function ModeBadge({ mode, rows }: { mode: AblationMode; rows: MetricsRequestRow[] }) {
  if (mode === "always") {
    return (
      <Hint label="--ablate: the sidecar's cut applies to every request.">
        <Badge variant="accent" className="cursor-default" tabIndex={0}>
          Ablation cut: every request
        </Badge>
      </Hint>
    );
  }
  const settled = rows.filter((row) => row.finish !== "failed" && row.finish !== "cancelled");
  const cut = settled.filter((row) => row.ablated).length;
  return (
    <Hint label="A gate decides which requests run with the dynamic LoRA or the ablation cut. The count covers the requests listed here.">
      <Badge variant="accent" className="cursor-default tabular-nums" tabIndex={0}>
        Gate: applied to {cut} of {settled.length}
      </Badge>
    </Hint>
  );
}

export function RecentRequests({ className }: { className?: string }) {
  const metrics = useLive((live) => live.metrics);
  // Every request the server keeps (its last 128), newest first; the table scrolls.
  const rows = useMemo(() => (metrics ? metrics.requests.slice().reverse() : []), [metrics]);
  const experts = rows.some((row) => row.expert_lookups > 0);
  const mode = metrics?.engine.ablation ?? null;
  const gated = mode === "dynamic";

  return (
    <Card className={cn("gap-3", className)}>
      <CardHeader>
        <CardTitle>
          <History className="size-4 text-muted-foreground" />
          Recent requests
        </CardTitle>
        <CardDescription>
          The newest first: {rows.length === 1 ? "the one request" : `all ${rows.length} requests`} the server keeps (its
          last 128).
        </CardDescription>
        {mode && metrics ? (
          <CardAction>
            <ModeBadge mode={mode} rows={metrics.requests} />
          </CardAction>
        ) : null}
      </CardHeader>
      <CardContent className="px-0">
        {rows.length === 0 ? (
          <div className="mx-4 flex h-[340px] items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
            No requests yet
          </div>
        ) : (
          <Table containerClassName="h-[340px] overflow-y-auto">
            <TableHeader className="sticky top-0 z-10 bg-card">
              <TableRow className="hover:bg-transparent">
                <Head className="pl-4">Time</Head>
                <Head>API</Head>
                <Head>Finish</Head>
                {gated ? (
                  <Head>
                    <Hint label="Whether the gate selected the request, which then ran with the dynamic LoRA or the ablation cut">
                      <span tabIndex={0} className="cursor-default">Gate</span>
                    </Hint>
                  </Head>
                ) : null}
                <Head className="text-right">Prompt</Head>
                <Head className="text-right">
                  <Hint label="Share of the prompt that came from the prefix cache">
                    <span tabIndex={0} className="cursor-default">From cache</span>
                  </Hint>
                </Head>
                <Head className="text-right">
                  <Hint label="Prompt tokens the model computed, not from the prefix cache (both passes for a gated request)">
                    <span tabIndex={0} className="cursor-default">Computed</span>
                  </Hint>
                </Head>
                <Head className="text-right">Output</Head>
                <Head className="text-right">TTFT</Head>
                <Head className="text-right">Prefill</Head>
                <Head className="text-right">Decode</Head>
                <Head className="text-right">
                  <Hint label="Share of the drafter's proposed tokens that the model accepted">
                    <span tabIndex={0} className="cursor-default">Drafts kept</span>
                  </Hint>
                </Head>
                {experts ? <Head className="pr-4 text-right">Experts</Head> : null}
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((row) => {
                const failed = row.finish === "failed" || row.finish === "cancelled";
                return (
                  <TableRow key={row.id} className={cn(failed && "text-muted-foreground")}>
                    <Cell className="pl-4 tabular-nums">{formatClock(row.time * 1000)}</Cell>
                    <Cell>{PROTOCOL[row.protocol] ?? row.protocol}</Cell>
                    <Cell>
                      <FinishBadge finish={row.finish} />
                    </Cell>
                    {gated ? <Cell>{failed ? "—" : <CutCell row={row} />}</Cell> : null}
                    <Cell className="text-right tabular-nums">{failed ? "—" : formatCount(row.prompt_tokens)}</Cell>
                    <Cell className="text-right tabular-nums">{failed ? "—" : formatRatio(row.hit_rate, 0)}</Cell>
                    <Cell className="text-right tabular-nums">{failed ? "—" : <FilledCell row={row} />}</Cell>
                    <Cell className="text-right tabular-nums">{failed ? "—" : formatCount(row.output_tokens)}</Cell>
                    <Cell className="text-right tabular-nums">{failed ? "—" : formatMs(row.ttft_ms)}</Cell>
                    <Cell className="text-right tabular-nums">{failed ? "—" : formatTokS(row.prefill_tok_s)}</Cell>
                    <Cell className="text-right tabular-nums">{failed ? "—" : formatTokS(row.decode_tok_s)}</Cell>
                    <Cell className="text-right tabular-nums">{failed ? "—" : drafts(row)}</Cell>
                    {experts ? (
                      <Cell className="pr-4 text-right tabular-nums">
                        {row.expert_lookups > 0 ? formatRatio(row.expert_hits / row.expert_lookups, 0) : "—"}
                      </Cell>
                    ) : null}
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}
