// The page's query client. Its server is the launcher, on this PC or on the LAN, so what the browser thinks of the
// internet says nothing about reaching it: queries and actions run whatever it says (`networkMode: "always"`). The
// library's default pauses them while the browser is "offline" and carries them out when it comes back, so a Load or
// an Unload clicked long before would run then.

import { MutationCache, QueryClient } from "@tanstack/react-query";

export function createQueryClient(onMutationError: (error: unknown) => void): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { refetchOnWindowFocus: false, retry: 1, networkMode: "always" },
      mutations: { networkMode: "always" },
    },
    // Every failed action tells the user why; callers add their own success toasts.
    mutationCache: new MutationCache({ onError: onMutationError }),
  });
}
