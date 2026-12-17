// A page with unsaved work (the model configuration) asks before the app's links leave it. The router here is a
// HashRouter, which has no navigation blocker, so the shell checks the page's guard on every link click.

/** Returns true when it took over the navigation (it asks the user, and goes to `path` itself if they agree). */
type LeaveGuard = (path: string) => boolean;

let guard: LeaveGuard | null = null;

/** Installs the open page's guard; returns the function that removes it. */
export function setLeaveGuard(next: LeaveGuard): () => void {
  guard = next;
  return () => {
    if (guard === next) guard = null;
  };
}

/** The route a link's `href` names (`#/models/x`), or null for any other link. */
export function routeOfHref(href: string | null): string | null {
  return href !== null && href.startsWith("#/") ? href.slice(1) : null;
}

/** Whether a click on a link was taken over by the open page's guard (the click is then cancelled). */
export function guardLink(href: string | null): boolean {
  const path = routeOfHref(href);
  return path !== null && guard !== null && guard(path);
}
