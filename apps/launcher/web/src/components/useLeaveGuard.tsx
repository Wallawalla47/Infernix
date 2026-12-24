// A page with unsaved work asks before anything leaves it: the app's links and buttons, the browser's Back and Forward,
// and closing or reloading the tab.

import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { useNavigate } from "react-router";

import { ConfirmDialog } from "@/components/common";
import { routeOfHref, setLeaveGuard } from "@/lib/leave-guard";

/** `dirty` is read when something is about to leave, so clearing it first leaves without a question. `description` says
 * what would be lost. */
export function useLeaveGuard(dirty: RefObject<boolean>, description: ReactNode): { goTo: (path: string) => void; dialog: ReactNode } {
  const navigate = useNavigate();
  const [leaveTo, setLeaveTo] = useState<string | null>(null);

  // This page's own history entry, to go back to when Back or Forward has already left it.
  const here = useRef({ href: "", state: null as unknown });
  useEffect(() => {
    here.current = { href: window.location.href, state: window.history.state };
  });

  useEffect(() => {
    const remove = setLeaveGuard(
      (path) => {
        if (!dirty.current) return false;
        setLeaveTo(path);
        return true;
      },
      // The router does not hear of the move, and the page's address is put back.
      (event) => {
        const path = routeOfHref(window.location.hash);
        if (!dirty.current || path === null || window.location.href === here.current.href) return;
        event.stopImmediatePropagation();
        window.history.pushState(here.current.state, "", here.current.href);
        setLeaveTo(path);
      },
    );
    const beforeUnload = (event: BeforeUnloadEvent) => {
      if (dirty.current) event.preventDefault();
    };
    window.addEventListener("beforeunload", beforeUnload);
    return () => {
      remove();
      window.removeEventListener("beforeunload", beforeUnload);
    };
  }, [dirty]);

  return {
    goTo: (path) => {
      if (dirty.current) setLeaveTo(path);
      else navigate(path);
    },
    dialog: (
      <ConfirmDialog
        open={leaveTo !== null}
        onOpenChange={(open) => {
          if (!open) setLeaveTo(null);
        }}
        title="Discard the unsaved changes?"
        description={description}
        confirmLabel="Discard and leave"
        destructive
        onConfirm={() => {
          const path = leaveTo;
          dirty.current = false;
          if (path) navigate(path);
        }}
      />
    ),
  };
}
