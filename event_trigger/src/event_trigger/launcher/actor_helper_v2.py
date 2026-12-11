"""Existing exact submit/wait transport, with host-rendered readable evidence."""

import json
import shlex
from pathlib import Path
import sys

from .actor_helper import source as original_source


def source(root):
    # Reuse the established uncertain-dispatch/143 recovery guards verbatim.
    # Only the presentation tail and local waiting intervals differ.
    program = original_source(root)
    marker = '  let registry = load("hybrid_actor_schema");'
    if program.count(marker) != 1:
        raise RuntimeError(
            "Established transport layout changed; revalidate the v2 adapter"
        )
    program = program.split(marker, 1)[0]
    old_prefix = shlex.join(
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
    new_prefix = old_prefix + " --compact"
    program = program.replace(
        "  let cmd = " + json.dumps(old_prefix) + ";",
        "  let cmd = " + json.dumps(new_prefix) + ";",
    )
    # Recovery has the same fixed CLI prefix; add the presentation flag there too.
    program = program.replace(
        "    cmd = " + json.dumps(old_prefix) + ";",
        "    cmd = " + json.dumps(new_prefix) + ";",
    )
    program = program.replace(
        "exec_command({cmd, yield_time_ms: 1000",
        "exec_command({cmd, yield_time_ms: 30000",
    )
    program = program.replace("yield_time_ms: 1000", "yield_time_ms: 60000")
    return (
        program
        + r"""
  if (packet.presentation_version !== "actor_view_v2" || !packet.decision_contract)
    throw new Error("Missing verified current decision presentation; do not infer or submit a decision");
  const views = [];
  for (const item of packet.view_images)
    views.push(await tools.view_image({path:item.path, detail:"original"}));
  const visible = {event:{event_id:packet.event.event_id,index:packet.event.index},
    input:packet.input, decision_contract:packet.decision_contract};
  for (const key of ["standing_context","types_added","presentation_guide"])
    if (packet[key]) visible[key] = packet[key];
  text(visible);
  for (const view of views) image(view.image_url,"original");
  store(key,{run:RUN,event_id:packet.event.event_id,delivered:true});
}""".replace("RUN", json.dumps(str(root)))
    )
