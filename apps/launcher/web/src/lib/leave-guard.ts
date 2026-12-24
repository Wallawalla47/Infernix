// A page with unsaved work (the model configuration, the model routes) asks before the app's links leave it. The router
// here is a HashRouter, which has no navigation blocker, so the shell checks the page's guard on every link click
// (components/useLeaveGuard.tsx installs it).

/** Returns true when it took over the navigation (it asks the user, and goes to `path` itself if they agree). */
type LeaveGuard = (path: string) => boolean;

let guard: LeaveGuard | null = null;
let historyGuard: ((event: PopStateEvent) => void) | null = null;

// The browser calls the listeners on `window` in the order they were added, so this one is added as the app loads, before
// the router's own: a page that must not be left by Back or Forward can stop the event there.
if (typeof window !== "undefined") window.addEventListener("popstate", (event) => historyGuard?.(event));

/** Installs the open page's guard, and what it does when Back or Forward has moved the browser off it (before the router
 * follows); returns the function that removes both. */
export function setLeaveGuard(next: LeaveGuard, onHistory: (event: PopStateEvent) => void): () => void {
  guard = next;
  historyGuard = onHistory;
  return () => {
    if (guard === next) guard = null;
    if (historyGuard === onHistory) historyGuard = null;
  };
}

/** The route a link's `href` names (`#/models/x`), or null for any other link. */
export function routeOfHref(href: string | null): string | null {
  return href !== null && href.startsWith("#/") ? href.slice(1) : null;
}

/** Whether going to `path` was taken over by the open page's guard: a button that navigates asks this first. */
export function guardPath(path: string): boolean {
  return guard !== null && guard(path);
}

/** Whether a click on a link was taken over by the open page's guard (the click is then cancelled). */
export function guardLink(href: string | null): boolean {
  const path = routeOfHref(href);
  return path !== null && guardPath(path);
}
