# Local changes to cpp-httplib 0.54.1

`httplib.h` is upstream 0.54.1 with two changes. Re-apply them when upgrading.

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
