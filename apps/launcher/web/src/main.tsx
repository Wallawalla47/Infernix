import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { QueryClientProvider } from "@tanstack/react-query";
import { toast } from "sonner";

import "./index.css";
import { App } from "./App";
import { errorMessage } from "./lib/api";
import { startEvents } from "./lib/events";
import { createQueryClient } from "./lib/query-client";

const queryClient = createQueryClient((error) => {
  toast.error(errorMessage(error));
});

startEvents(queryClient);

const root = document.getElementById("root");
if (root === null) throw new Error("missing #root");

createRoot(root).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </StrictMode>,
);
