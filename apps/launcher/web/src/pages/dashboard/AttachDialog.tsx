import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { FolderOpen } from "lucide-react";
import { toast } from "sonner";

import { PathPicker } from "@/components/PathPicker";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api } from "@/lib/api";

/**
 * Attach to an infernix-serve the launcher did not start (one started from a script, say): the dashboard then shows
 * its stats and log and the launcher routes requests to it, read-only; Detach (or the server stopping) ends it.
 */
export function AttachDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const [port, setPort] = useState("8080");
  const [logFile, setLogFile] = useState("");
  const [picking, setPicking] = useState(false);
  const attach = useMutation({
    mutationFn: () => api.attach(Number(port), logFile.trim()),
    onSuccess: () => {
      toast.success(`Attaching to the server on port ${port}`);
      onOpenChange(false);
    },
  });
  const portNumber = Number(port);
  const valid = Number.isInteger(portNumber) && portNumber > 0 && portNumber < 65536;

  return (
    <>
      <Dialog open={open} onOpenChange={onOpenChange}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Attach to a running server</DialogTitle>
            <DialogDescription>
              An infernix-serve you started yourself, on this computer. The dashboard shows its stats and log and
              requests go to it; the launcher never stops or restarts it, and loads no other model until you detach.
            </DialogDescription>
          </DialogHeader>
          <div className="flex flex-col gap-3">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="attach-port">Port (on 127.0.0.1)</Label>
              <Input
                id="attach-port"
                inputMode="numeric"
                value={port}
                onChange={(event) => setPort(event.target.value.replace(/[^0-9]/g, ""))}
              />
            </div>
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="attach-log">Its log file (optional: its --log-file)</Label>
              <div className="flex gap-2">
                <Input
                  id="attach-log"
                  placeholder="No log: its console keeps it"
                  value={logFile}
                  onChange={(event) => setLogFile(event.target.value)}
                />
                <Button variant="outline" size="icon" aria-label="Choose the log file" onClick={() => setPicking(true)}>
                  <FolderOpen />
                </Button>
              </div>
            </div>
          </div>
          <DialogFooter>
            <Button variant="ghost" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button disabled={!valid || attach.isPending} onClick={() => attach.mutate()}>
              Attach
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
      <PathPicker
        open={picking}
        onOpenChange={setPicking}
        title="The server's log file"
        confirmLabel="Use this file"
        files={{ extensions: [".log", ".txt"] }}
        onSelect={(path) => setLogFile(path)}
      />
    </>
  );
}
