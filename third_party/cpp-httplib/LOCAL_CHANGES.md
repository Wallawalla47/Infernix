# Local changes to cpp-httplib 0.54.1

`httplib.h` is upstream 0.54.1 with four changes. Re-apply them when upgrading.

- **A stop ends the connections** (`Server::end_connections`, `Server::set_stop_grace`, members
  `connections_`, `connections_mutex_`, `connections_ended_`, `stop_grace_`): `process_and_close_socket` records
  the socket while it serves it and forgets it before closing it; `end_connections` waits up to the grace for the
  list to empty and then shuts down what is left (on Windows closes it, since Winsock's shutdown wakes no wait), which returns a worker that waits for a client that does not read
  or sends its body in drips. Without it a stop waits for each such worker's own read or write limit, or without
  limit. `infernix-serve` sets a stop grace of 2 s: when `listen_internal` stops accepting, a connection that has
  waited that long for its client (request not read, or socket not writable) is ended
  (`end_waiting_connections`, `set_answering`); one being answered is waited for, as long as that takes.
  `infernix-launcher` calls `end_connections` itself, after it has stopped the model, which ends all that are left.
  On Windows a socket is closed under its worker: a descriptor handed out again in the microseconds before the
  worker sees the error would be read by it.
- **`process_and_close_socket` is protected** (upstream: private), so the launcher's second listener
  (`launcher/listener.h`) serves its connections as the first does.

- **Keep-alive buffer** (`Server::set_keep_alive_timeout_buffer`, member `keep_alive_timeout_buffer_sec_`): an idle
  connection stays open that many seconds past the `Keep-Alive: timeout=` value the server advertises. The header
  still carries `set_keep_alive_timeout`'s value; the two `process_server_socket` calls (plain and SSL) wait for
  the sum. A client that retires a pooled connection at the advertised deadline then always closes first and
  never writes a request onto a connection the server is closing (nginx's second `keepalive_timeout` parameter
  and Node's `keepAliveTimeoutBuffer` do the same). `infernix-serve` and `infernix-launcher` set 10 s.

- **Worker pool failures do not end the process** (Infernix RX-1014): `ThreadPool::enqueue` refuses a job it
  cannot queue (`std::bad_alloc`) instead of throwing out of the accept loop, constructs a dynamic worker in its
  list node (`emplace_back(callable)`: a failed allocation starts no thread, a failed start leaves no joinable
  thread behind) and keeps the job queued for the next free worker when no worker can be added;
  `finished_threads_` is a list that a retiring worker splices its node into (no allocation in a worker); and
  `Server::listen_internal` shuts the task queue down on every exit (a `scope_exit`), so the pool is never
  destroyed with joinable workers.
