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
import { Switch } from "@/components/ui/switch";
import { api } from "@/lib/api";

/** Each new attachment defaults to read-only, even after taking control of a previous server. */
export function AttachDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const [port, setPort] = useState("8080");
  const [logFile, setLogFile] = useState("");
  const [picking, setPicking] = useState(false);
  const [control, setControl] = useState(false);
  const attach = useMutation({
    mutationFn: () => api.attach(Number(port), logFile.trim(), control),
    onSuccess: () => {
      toast.success(`${control ? "Taking control of" : "Attaching to"} the server on port ${port}`);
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
              Connect to an infernix-serve on this computer to see its stats and route requests to it.
              The loaded model stays in memory.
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
                  placeholder={control ? "Use the server's log if available" : "Leave logs in its console"}
                  value={logFile}
                  onChange={(event) => setLogFile(event.target.value)}
                />
                <Button variant="outline" size="icon" aria-label="Choose the log file" onClick={() => setPicking(true)}>
                  <FolderOpen />
                </Button>
              </div>
            </div>
            <div className="flex items-center justify-between gap-3">
              <Label htmlFor="take-control">Take control</Label>
              <Switch id="take-control" checked={control} onCheckedChange={setControl} disabled={attach.isPending} />
            </div>
            <p className="text-sm text-muted-foreground" aria-live="polite">
              {control
                ? "Unload, switching models and quitting the launcher will stop this server. Restart and watchdog recovery use its original command and the launcher's environment."
                : "Read-only. Detach leaves the server running. You must detach before switching models."}
            </p>
          </div>
          <DialogFooter>
            <Button variant="ghost" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button disabled={!valid || attach.isPending} onClick={() => attach.mutate()}>
              {control ? "Take control" : "Attach"}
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
