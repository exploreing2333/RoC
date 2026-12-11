"""Fixed code-mode event adapter; only public decisions vary between calls."""

import json
import shlex
import sys
from pathlib import Path


def source(root):
    prefix = shlex.join(
        [
            "env",
            "PYTHONPATH=" + str(Path(__file__).resolve().parents[2]),
            sys.executable,
            "-m",
            "event_trigger.launcher.cli",
            "actor",
            "--run",
            str(root),
        ]
    )
    # Shell quoting below protects JSON including quotes, $, backticks and newlines.
    return r"""async (decision = null) => {
  const key = "hybrid_actor_event";
  const old = load(key);
  const quote = value => "'" + value.replaceAll("'", "'\\''") + "'";
  let cmd = PREFIX;
  if (decision !== null) {
    if (!old || old.run !== RUN || !old.event_id || !old.delivered)
      throw new Error("No successfully delivered current event to decide");
    const acknowledged = load("hybrid_actor_schema_pending");
    if (acknowledged && acknowledged.run === RUN && acknowledged.event_id === old.event_id)
      store("hybrid_actor_schema", acknowledged);
    cmd += " --event " + quote(old.event_id) + " --decision-json " + quote(JSON.stringify(decision));
    // Never replay a submitted decision, including after an uncertain tool failure.
    store(key, {run: RUN, submitted: old.event_id, delivered: false});
  }
  const phase = decision === null ? "fetch" : "submit_and_wait";
  let result, sessionId = null, output = "", operation = "exec_command";
  const failTransport = (kind, cause = null) => {
    const diagnostic = {
      error: "local_actor_transport_failed", kind, phase, operation,
      exit_code: Number.isInteger(result?.exit_code) ? result.exit_code : null,
      session_id: sessionId,
      submitted_event_id: decision === null ? null : old.event_id,
      replay_allowed: false, output_present: output.length > 0,
      output_chars: output.length, public_output_tail: output.slice(-2048),
      ...(cause ? {tool_error_name: cause.name || "Error",
                    tool_error: String(cause.message || cause).slice(-512)} : {})
    };
    store("hybrid_actor_transport_error", diagnostic);
    throw new Error(JSON.stringify(diagnostic));
  };
  try {
    result = await tools.exec_command({cmd, yield_time_ms: 1000, max_output_tokens: 24000});
  } catch (error) { failTransport("tool_exception", error); }
  while (true) {
    while (true) {
      if (typeof result?.output === "string") output += result.output;
      if (Number.isInteger(result?.session_id)) sessionId = result.session_id;
      // Explicit completion wins over a retained handle. Missing status keeps
      // waiting on this same process, without submitting its command again.
      if (Number.isInteger(result?.exit_code)) break;
      if (sessionId === null) failTransport("missing_exit_status_and_session");
      operation = "write_stdin";
      try {
        result = await tools.write_stdin({session_id: sessionId, chars: "",
                                          yield_time_ms: 1000, max_output_tokens: 24000});
      } catch (error) { failTransport("tool_exception", error); }
    }
    if (result.exit_code !== 143) break;
    // SIGTERM can end only the CLI's local waiting process. Recover through a
    // distinct receipt-checked wait operation, never the original submit call.
    cmd = PREFIX;
    if (decision !== null)
      cmd += " --resume-event " + quote(old.event_id)
          + " --resume-decision-json " + quote(JSON.stringify(decision));
    store("hybrid_actor_transport_recovery", {run: RUN,
      submitted_event_id: decision === null ? null : old.event_id,
      prior_exit_code: 143, physical_dispatch: false});
    sessionId = null;
    output = "";
    operation = "exec_resume_wait";
    try {
      result = await tools.exec_command({cmd, yield_time_ms: 1000, max_output_tokens: 24000});
    } catch (error) { failTransport("tool_exception", error); }
  }
  if (result.exit_code !== 0) failTransport("nonzero_exit");
  let packet;
  try { packet = JSON.parse(output); }
  catch (error) { operation = "decode_packet"; failTransport("invalid_public_packet", error); }
  if (packet.finished) {
    store(key, {run: RUN, finished: true});
    text(packet);
    return;
  }
  store(key, {run: RUN, event_id: packet.event.event_id, delivered: false});
  let registry = load("hybrid_actor_schema");
  if (!registry || registry.run !== RUN || registry.generation !== packet.context_generation)
    registry = {run: RUN, generation: packet.context_generation, definitions: {}, roots: {}};
  const definitions = {...registry.definitions}, roots = {...registry.roots}, added = {};
  const differences = (before, after, path = "") => {
    if (JSON.stringify(before) === JSON.stringify(after)) return [];
    if (before && after && typeof before === "object" && typeof after === "object"
        && Array.isArray(before) === Array.isArray(after)
        && (!Array.isArray(before) || before.length === after.length)) {
      const operations = [], escape = k => k.replaceAll("~", "~0").replaceAll("/", "~1");
      for (const k of Object.keys(before))
        if (!(k in after)) operations.push({op:"remove", path:path+"/"+escape(k)});
      for (const [k, value] of Object.entries(after)) {
        const child = path+"/"+escape(k);
        if (!(k in before)) operations.push({op:"add", path:child, value});
        else operations.push(...differences(before[k], value, child));
      }
      return operations;
    }
    return [{op:"replace", path, value:after}];
  };
  let schema;
  if (packet.decision_schema) {
    const { $defs, ...root } = packet.decision_schema;
    for (const [id, value] of Object.entries($defs || {})) {
      if (id in definitions && JSON.stringify(definitions[id]) !== JSON.stringify(value))
        throw new Error("Host reused a schema definition identity with different content");
      if (!(id in definitions)) added[id] = value;
      definitions[id] = value;
    }
    const identity = JSON.stringify(root);
    let representation;
    if (roots[identity]) representation = typeof roots[identity] === "string"
      ? {root_ref:roots[identity]} : roots[identity];
    else {
      representation = {root};
      for (const [prior, ref] of Object.entries(roots)) {
        if (typeof ref !== "string") continue;
        const candidate = {root_ref:ref, root_updates:differences(JSON.parse(prior), root)};
        if (JSON.stringify(candidate).length < JSON.stringify(representation).length)
          representation = candidate;
      }
      roots[identity] = representation.root ? packet.event.event_id + "#/decision_schema/root" : representation;
    }
    schema = {...representation, definitions_added: added,
      references: "root_ref names a previously delivered full decision_schema/root; apply root_updates as ordered JSON Patch operations to reconstruct this exact current root. Resolve #/$defs from the acknowledged definitions_added registry in this episode/context generation."};
  }
  // Finish loading all requested views before emitting the atomic evidence batch.
  const views = [];
  for (const item of packet.view_images)
    views.push(await tools.view_image({path: item.path, detail: "original"}));
  // Image descriptors and evidence paths already occur in the projected input.
  // Keep transport filenames/duplicate images in the adapter, not conversation.
  const event = {event_id:packet.event.event_id, index:packet.event.index};
  text({event, input: packet.input,
        ...(schema ? {decision_schema: schema} : {decision_contracts: packet.decision_contracts})});
  for (const view of views) image(view.image_url, "original");
  // Preparing/emitting a batch is not proof of transport. Its definitions are
  // reusable only after the next decision acknowledges this delivered event.
  store("hybrid_actor_schema_pending", {...registry, definitions, roots, event_id: packet.event.event_id});
  store(key, {run: RUN, event_id: packet.event.event_id, delivered: true});
}""".replace("PREFIX", json.dumps(prefix)).replace("RUN", json.dumps(str(root)))
