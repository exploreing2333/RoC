# Actor transport

The controller supports a local actor channel and a stdio JSON-RPC app-server transport. Both use the same structured decision schema, event evidence and execution admission checks.

The local channel waits for an authorized actor to answer each review. `event-trigger actor-task --run /external/run` produces the prompt and commands for that run's frozen source. The framework does not create, impersonate or silently change the model settings of an existing actor.

The app-server adapter is provided by `event_trigger.adapters.codex`. The caller supplies a compatible executable and credentials outside the project. The isolated actor launch uses Linux chroot and requires root privileges during setup; the child drops to an unprivileged uid before execution. The local actor channel does not create this jail. `DecisionTransport` implements request, notify, next_message and close. The session initializes the server, starts one persistent thread, submits turns with the current output schema and consumes notifications through completion. Only completed structured decisions can reach execution admission. An uncertain physical dispatch is not automatically replayed.

The configured model and reasoning effort are recorded in the deployment. Authentication, provider logs and episode outputs are excluded from source distributions. The actor receives public observations and execution evidence through the controller's scoped tools. Environment internals, reward labels, hidden task state and unrelated episodes remain outside that interface.

See `event_trigger.policy_agent.robodojo` for the transport implementation and `docs/INTERFACES.md` for decision and execution contracts.
