import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

/** Copies text, falling back to a hidden textarea where the async clipboard is unavailable
 * (plain http on a LAN address is not a secure context). */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through to the textarea route
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    // Inside the open dialog or menu, which takes the focus back from anything outside it, and with it the selection.
    const focused = document.activeElement;
    const host = focused?.closest('[role="dialog"], [role="alertdialog"], [role="menu"]') ?? document.body;
    host.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    host.removeChild(area);
    if (focused instanceof HTMLElement) focused.focus({ preventScroll: true });
    return ok;
  } catch {
    return false;
  }
}

/** Where a key moves the choice in a radio group of `count` options, from `index` (the arrows wrap around); null for any other key. */
export function radioStep(key: string, index: number, count: number): number | null {
  if (key === "ArrowDown" || key === "ArrowRight") return (index + 1) % count;
  if (key === "ArrowUp" || key === "ArrowLeft") return (index + count - 1) % count;
  if (key === "Home") return 0;
  if (key === "End") return count - 1;
  return null;
}

export function downloadText(fileName: string, text: string): void {
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function readStorage(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function writeStorage(key: string, value: string | null): void {
  try {
    if (value === null) {
      window.localStorage.removeItem(key);
    } else {
      window.localStorage.setItem(key, value);
    }
  } catch {
    // storage unavailable (private window, blocked site data): the preference is per-visit only
  }
}

/** Path separator of a host path ("\\" for Windows drive or UNC paths). */
export function pathSeparator(path: string): "\\" | "/" {
  return /^[A-Za-z]:/.test(path) || path.startsWith("\\\\") || path.includes("\\") ? "\\" : "/";
}

export function joinPath(dir: string, name: string): string {
  const sep = pathSeparator(dir);
  if (dir.endsWith("\\") || dir.endsWith("/")) return dir + name;
  return dir + sep + name;
}

/** A path as typed or pasted into a box: trimmed, and without the double quotes around it that Windows Explorer's
 * "Copy as path" adds (no Windows path can hold a `"`, so a surrounding pair is never part of the name). */
export function cleanPath(text: string): string {
  const trimmed = text.trim();
  return trimmed.length >= 2 && trimmed.startsWith('"') && trimmed.endsWith('"') ? trimmed.slice(1, -1).trim() : trimmed;
}

/** Breadcrumb segments of a host path, each with the path up to it. A UNC share (`\\server\share`) is one
 * rooted segment: its parent folders are never a relative path. */
export function pathCrumbs(path: string): { name: string; path: string }[] {
  if (path.length === 0) return [];
  const sep = pathSeparator(path);
  const out: { name: string; path: string }[] = [];
  if (sep === "/") {
    out.push({ name: "/", path: "/" });
    let current = "";
    for (const part of path.split("/").filter((p) => p.length > 0)) {
      current += `/${part}`;
      out.push({ name: part, path: current });
    }
    return out;
  }
  const parts = path.split("\\").filter((p) => p.length > 0);
  const unc = path.startsWith("\\\\") && parts.length >= 2;
  let current = "";
  parts.forEach((part, index) => {
    if (unc && index === 0) return; // joined with the share below
    if (unc && index === 1) {
      current = `\\\\${parts[0]}\\${part}\\`;
      out.push({ name: `\\\\${parts[0]}\\${part}`, path: current });
      return;
    }
    current = index === 0 ? `${part}\\` : joinPath(current, part);
    out.push({ name: part, path: current });
  });
  return out;
}

/** The folder part of a file path (either separator). */
export function dirName(path: string): string {
  const cut = Math.max(path.lastIndexOf("\\"), path.lastIndexOf("/"));
  return cut > 0 ? path.slice(0, cut) : path;
}

/** Whether `path` is `dir` or below it (separators and case as Windows compares them). */
export function pathInside(path: string, dir: string): boolean {
  const norm = (text: string) => text.replace(/\\/g, "/").replace(/\/+$/, "").toLowerCase();
  const outer = norm(dir);
  return outer.length > 0 && (norm(path) === outer || norm(path).startsWith(`${outer}/`));
}

export function baseName(path: string): string {
  const parts = path.split(/[\\/]/).filter((part) => part.length > 0);
  return parts.length > 0 ? parts[parts.length - 1] : path;
}

/** "owner/name" from "owner/name", "https://huggingface.co/owner/name[/...]" or "hf.co/owner/name". */
export function parseRepo(input: string): string | null {
  const text = input.trim();
  if (text.length === 0) return null;
  const url = text.match(/^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([^/\s]+)\/([^/\s?#]+)/i);
  // A dataset's or Space's page (and the models/ prefix) is no model repository's "owner/name".
  if (url) return /^(?:datasets|spaces|models)$/i.test(url[1]) ? null : `${url[1]}/${url[2]}`;
  const plain = text.match(/^([A-Za-z0-9][\w.-]*)\/([\w.-]+)$/);
  return plain ? `${plain[1]}/${plain[2]}` : null;
}

export function sum(values: number[]): number {
  let total = 0;
  for (const value of values) total += value;
  return total;
}
