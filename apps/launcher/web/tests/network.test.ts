// The page's query client (lib/query-client.ts) while the browser says it is offline: the launcher is on this PC or the
// LAN, so queries and actions must run at once, not wait for the browser to come back (IC-D219). Run by `npm test`
// (scripts/test.mjs).
import { MutationObserver, onlineManager } from "@tanstack/react-query";

import { createQueryClient } from "@/lib/query-client";

export async function run(): Promise<string[]> {
  const failures: string[] = [];
  const check = (ok: boolean, what: string) => {
    if (!ok) failures.push(what);
  };
  const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
  const client = createQueryClient(() => undefined);
  onlineManager.setOnline(false);
  try {
    let loads = 0;
    const mutation = new MutationObserver(client, { mutationFn: async () => ++loads });
    void mutation.mutate().catch(() => undefined);
    await sleep(20);
    check(loads === 1, "an action runs while the browser says offline");
    let reads = 0;
    void client.fetchQuery({ queryKey: ["x"], queryFn: async () => ++reads }).catch(() => undefined);
    await sleep(20);
    check(reads === 1, "a query runs while the browser says offline");
  } finally {
    onlineManager.setOnline(true);
    client.clear();
  }
  return failures;
}
