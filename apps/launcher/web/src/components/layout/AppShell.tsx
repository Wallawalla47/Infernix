import { useEffect, useState, type ReactNode } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router";
import { toast } from "sonner";
import {
  Boxes,
  ChartColumnBig,
  CloudDownload,
  Copy,
  LayoutDashboard,
  Menu,
  MessageSquare,
  Monitor,
  Moon,
  Pin,
  Plug,
  Scissors,
  ScrollText,
  Settings as SettingsIcon,
  Sun,
  WifiOff,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";

import { SessionMenu } from "@/components/admin/SignIn";
import { IncidentIcon, IncidentLine } from "@/components/IncidentBanner";
import { Logo } from "@/components/Logo";
import { StateDot } from "@/components/StateBadge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { guardLink, guardPath } from "@/lib/leave-guard";
import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import { Hint } from "@/components/ui/tooltip";
import { useLive } from "@/lib/events";
import { STATE_LABELS, formatTokS } from "@/lib/format";
import { useEndpoints, useMediaQuery, useNow } from "@/lib/hooks";
import { useTheme, type Theme } from "@/lib/theme";
import { cn, copyText } from "@/lib/utils";

interface NavItem {
  to: string;
  label: string;
  icon: LucideIcon;
  end?: boolean;
}

const NAV: NavItem[] = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/chat", label: "Chat", icon: MessageSquare },
  { to: "/models", label: "Models", icon: Boxes },
  { to: "/discover", label: "Discover", icon: CloudDownload },
  { to: "/dynamic-lora", label: "Dynamic LoRA", icon: Scissors },
  { to: "/connect", label: "Connect", icon: Plug },
  { to: "/usage", label: "Usage", icon: ChartColumnBig },
  { to: "/logs", label: "Logs", icon: ScrollText },
  { to: "/settings", label: "Settings", icon: SettingsIcon },
];

function pageTitle(pathname: string): string {
  if (pathname.startsWith("/models/")) return "Configure model";
  const item = NAV.find((nav) => (nav.end ? pathname === nav.to : pathname.startsWith(nav.to)));
  return item?.label ?? "Infernix";
}

function NavList({ compact = false, onNavigate }: { compact?: boolean; onNavigate?: () => void }) {
  return (
    <nav className={cn("flex shrink-0 flex-col gap-1", compact ? "items-center" : "px-3")} aria-label="Main">
      {NAV.map((item) => {
        const link = (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.end}
            onClick={onNavigate}
            aria-label={compact ? item.label : undefined}
            className={({ isActive }) =>
              cn(
                "group relative flex items-center rounded-lg text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-ring",
                compact ? "size-10 justify-center" : "h-11 gap-3 px-3 md:h-10",
                isActive
                  ? "bg-linear-to-r from-sidebar-accent to-sidebar-accent/50 font-semibold text-sidebar-accent-foreground before:absolute before:left-0 before:h-5 before:w-0.5 before:rounded-full before:bg-primary"
                  : "text-sidebar-foreground/75 hover:bg-sidebar-accent/60 hover:text-sidebar-foreground",
              )
            }
          >
            {({ isActive }) => (
              <>
                <item.icon className={cn("size-[18px]", isActive ? "text-primary-text" : "text-muted-foreground group-hover:text-foreground")} />
                {compact ? null : item.label}
              </>
            )}
          </NavLink>
        );
        // The tooltip trigger wraps the link: Radix's Slot would join NavLink's className function
        // into a string.
        return compact ? (
          <Hint key={item.to} label={item.label} side="right">
            <span className="flex">{link}</span>
          </Hint>
        ) : (
          link
        );
      })}
    </nav>
  );
}

/** The status card's state as one dot, for the compact sidebar; it links to the dashboard. */
function LiveStatusDot() {
  const instance = useLive((live) => live.instance);
  const state = instance?.state ?? "idle";
  const name = instance?.alias ?? instance?.name ?? null;
  return (
    <Hint label={name ? `${STATE_LABELS[state]} · ${name}` : "No model loaded"} side="right">
      <NavLink
        to="/"
        aria-label={name ? `${STATE_LABELS[state]}: ${name}` : "No model loaded"}
        className="flex size-8 items-center justify-center rounded-md hover:bg-sidebar-accent/60"
      >
        <StateDot state={state} />
      </NavLink>
    </Hint>
  );
}

function LiveStatus() {
  const instance = useLive((live) => live.instance);
  const metrics = useLive((live) => live.metrics);
  const launcher = useLive((live) => live.launcher);
  const state = instance?.state ?? "idle";
  const rate = metrics?.live.tok_s ?? null;
  const activity =
    metrics?.live.state === "reading"
      ? "Reading a prompt"
      : metrics?.live.state === "generating" && rate !== null
        ? formatTokS(rate)
        : "Ready for requests";
  return (
    <div className="mx-3 rounded-xl border bg-card p-3 shadow-xs">
      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        <StateDot state={state} />
        <span>{STATE_LABELS[state]}</span>
        {instance && instance.waiting > 0 ? <span className="ml-auto tabular-nums">{instance.waiting} waiting</span> : null}
      </div>
      <div className="mt-1.5 truncate text-sm font-medium" title={instance?.name ?? undefined}>
        {instance?.alias ?? instance?.name ?? "No model loaded"}
      </div>
      {state === "ready" || instance?.phase ? (
        <div className="mt-1 text-xs text-muted-foreground tabular-nums [overflow-wrap:anywhere]">
          {state === "ready" ? activity : instance?.phase}
        </div>
      ) : null}
      <IncidentLine />
      {launcher ? <div className="mt-2 border-t pt-2 text-[11px] text-muted-foreground">Launcher {launcher.version}</div> : null}
    </div>
  );
}

function SidebarContent({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto overscroll-contain pb-4">
      <div className="flex h-14 shrink-0 items-center border-b border-sidebar-border px-5">
        <Logo />
      </div>
      <NavList onNavigate={onNavigate} />
      <div className="mt-auto">
        <LiveStatus />
      </div>
    </div>
  );
}

/** The sidebar as an icon rail, for windows between the phone layout and lg (half a 1920-pixel
 * screen, for one), so the page keeps its width. */
function CompactSidebarContent() {
  return (
    <div className="flex h-full flex-col items-center gap-4 overflow-y-auto overscroll-contain pb-4">
      <Logo compact className="h-14 w-full shrink-0 justify-center border-b border-sidebar-border" />
      <NavList compact />
      <div className="mt-auto flex flex-col items-center gap-1">
        <IncidentIcon />
        <LiveStatusDot />
      </div>
    </div>
  );
}

function ThemeMenu() {
  const { theme, setTheme, resolved } = useTheme();
  const Icon = theme === "system" ? Monitor : resolved === "dark" ? Moon : Sun;
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" size="icon-sm" aria-label="Theme">
          <Icon />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuLabel>Theme</DropdownMenuLabel>
        <DropdownMenuRadioGroup value={theme} onValueChange={(value) => setTheme(value as Theme)}>
          <DropdownMenuRadioItem value="dark">
            <Moon /> Dark
          </DropdownMenuRadioItem>
          <DropdownMenuRadioItem value="light">
            <Sun /> Light
          </DropdownMenuRadioItem>
          <DropdownMenuRadioItem value="system">
            <Monitor /> System
          </DropdownMenuRadioItem>
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** The two base URLs tools need, one click each to copy, and the way to the setup snippets. */
function EndpointMenu() {
  const endpoints = useEndpoints();
  const navigate = useNavigate();
  const copy = async (label: string, url: string) => {
    if (await copyText(url)) toast.success(`${label} base URL copied`);
    else toast.error("Copy failed: select the address and copy it by hand");
  };
  const rows = [
    { label: "OpenAI", url: endpoints.openai },
    { label: "Anthropic", url: endpoints.anthropic },
  ];
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="outline" size="sm" className="max-sm:size-10 max-sm:px-0" aria-label="Endpoints">
          <Plug />
          <span className="hidden sm:inline">Endpoints</span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-80 max-w-[calc(100vw-1rem)]">
        <DropdownMenuLabel>Copy a base URL</DropdownMenuLabel>
        {rows.map((row) => (
          <DropdownMenuItem key={row.label} onSelect={() => void copy(row.label, row.url)}>
            <Copy />
            <span className="w-20 shrink-0">{row.label}</span>
            <code className="min-w-0 truncate font-mono text-xs text-muted-foreground">{row.url}</code>
          </DropdownMenuItem>
        ))}
        <DropdownMenuSeparator />
        <DropdownMenuItem
          onSelect={() => {
            if (!guardPath("/connect")) navigate("/connect");
          }}
        >
          <Plug />
          Set up a coding tool…
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** The loaded model's state in the header, for windows whose sidebar is the icon rail or a sheet:
 * the full sidebar's status card says the same. */
function StatusPill() {
  const instance = useLive((live) => live.instance);
  const state = instance?.state ?? "idle";
  return (
    <NavLink
      to="/"
      className="hidden min-w-0 items-center gap-2 rounded-full border bg-card/60 px-3 py-1 text-xs sm:flex lg:hidden"
    >
      <StateDot state={state} />
      <span className="font-medium">{STATE_LABELS[state]}</span>
      {instance?.alias ? <span className="max-w-48 truncate text-muted-foreground">{instance.alias}</span> : null}
      {instance?.pinned && state !== "idle" ? (
        <Pin className="size-3 shrink-0 text-muted-foreground" aria-label="pinned: every request goes to this model" />
      ) : null}
      {instance?.pending_model ? <span className="text-muted-foreground">· switching</span> : null}
    </NavLink>
  );
}

const bootTime = Date.now();

function OfflineBanner() {
  const connected = useLive((live) => live.connected);
  const everConnected = useLive((live) => live.everConnected);
  const since = useLive((live) => live.disconnectedAt);
  const refusal = useLive((live) => live.refusal);
  const now = useNow(1000);
  // Give the first connection (and brief reconnects) a moment before alarming anyone.
  const show = !connected && (everConnected ? since !== null && now - since > 1500 : now - bootTime > 2500);
  if (!show) return null;
  return (
    <div role="status" className="flex items-center gap-2 border-b border-critical/40 bg-critical/10 px-4 py-2 text-sm md:px-6">
      <WifiOff className="size-4 shrink-0 text-critical" />
      <span className="font-medium">{refusal === null ? "Launcher offline" : "The launcher refuses this browser"}</span>
      <span className="text-muted-foreground">
        {refusal ?? "Reconnecting… the page updates again once infernix-launcher is reachable."}
      </span>
    </div>
  );
}

export function AppShell({ children }: { children?: ReactNode }) {
  const location = useLocation();
  const [menuOpen, setMenuOpen] = useState(false);
  const title = pageTitle(location.pathname);
  const full = useMediaQuery("(min-width: 64rem)");

  useEffect(() => {
    document.title = `${title} · Infernix Launcher`;
  }, [title]);

  // A page opens at its top, not at the scroll position of the page before it.
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [location.pathname]);

  return (
    <div
      className="flex min-h-dvh w-full"
      onClickCapture={(event) => {
        // A page with unsaved work may ask before a link leaves it.
        const link = (event.target as Element).closest("a[href]");
        if (link && !event.defaultPrevented && guardLink(link.getAttribute("href"))) event.preventDefault();
      }}
    >
      <aside className={cn("sticky top-0 hidden h-dvh shrink-0 border-r bg-sidebar md:block", full ? "w-60" : "w-16")}>
        {full ? <SidebarContent /> : <CompactSidebarContent />}
      </aside>

      <Sheet open={menuOpen} onOpenChange={setMenuOpen}>
        <SheetContent side="left" className="bg-sidebar p-0">
          <SheetTitle className="sr-only">Navigation</SheetTitle>
          <SheetDescription className="sr-only">Pages of the Infernix Launcher</SheetDescription>
          <SidebarContent onNavigate={() => setMenuOpen(false)} />
        </SheetContent>
      </Sheet>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-14 items-center gap-2 border-b bg-card/90 px-3 backdrop-blur-md md:gap-3 md:px-6">
          <Button variant="ghost" size="icon-sm" className="md:hidden" aria-label="Open the menu" onClick={() => setMenuOpen(true)}>
            <Menu />
          </Button>
          <div className="min-w-0 truncate text-sm font-semibold md:text-base">{title}</div>
          <div className="ml-auto flex min-w-0 items-center gap-2">
            <StatusPill />
            <EndpointMenu />
            <ThemeMenu />
            <SessionMenu />
          </div>
        </header>
        <OfflineBanner />
        <main className="mx-auto w-full max-w-[1600px] min-w-0 flex-1 px-3 py-4 sm:px-4 sm:py-5 md:px-6 md:py-6">{children ?? <Outlet />}</main>
      </div>
    </div>
  );
}
