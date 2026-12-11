"""Fixed helpers: background window routing and one bounded batch per judgment."""

import json
from pathlib import Path
import shlex
import sys


def prefix(root):
    source = Path(__file__).resolve().parents[2]
    manifest = Path(root) / "launch_manifest.json"
    if manifest.exists():
        from .source_tree import import_root

        try:
            source = import_root(json.loads(manifest.read_text())["framework_source"])
        except FileNotFoundError as error:
            raise ValueError(
                "Frozen source unavailable; no live-source fallback"
            ) from error
    return shlex.join(
        [
            "env",
            "PYTHONPATH=" + str(source),
            sys.executable,
            "-m",
            "event_trigger.launcher.cli",
            "delegate",
            "--run",
            str(root),
        ]
    )


EXECUTE = r"""
  const quote = value => "'" + value.replaceAll("'", "'\\''") + "'";
  const execute = async suffix => {
    const action = suffix.match(/--action ([a-z-]+)/)?.[1];
    const routingRead = ["router-next","coordinator-resume"].includes(action);
    const routingToken = routingRead ? Array.from({length:4},()=>Math.floor(Math.random()*0x100000000).toString(16).padStart(8,"0")).join("") : null;
    const cmd = PREFIX + suffix + (routingToken ? " --metadata-request " + quote(routingToken) : "");
    const retryableRead = routingRead || ["await-next","view","page","evidence-page"].includes(action);
    while (true) {
      let result = await tools.exec_command({cmd,yield_time_ms:30000,max_output_tokens:12000});
      let output = "";
      while (true) {
        output += result.output || "";
        if (Number.isInteger(result.exit_code)) break;
        if (!Number.isInteger(result.session_id)) throw new Error("Missing process receipt; never replay");
        result = await tools.write_stdin({session_id:result.session_id,chars:"",yield_time_ms:60000,max_output_tokens:12000});
      }
      // A confirmed terminated read/wait cannot have dispatched a robot action.
      // Routing reads retain one request token and the exact native delivery
      // receipt, so a consumed cursor cannot skip a window after interruption.
      // Action submissions and uncertain process receipts never retry.
      if (result.exit_code === 143 && retryableRead) {
        await new Promise(resolve=>setTimeout(resolve,1000));
        continue;
      }
      if (result.exit_code !== 0) throw new Error("Host command failed, no replay: " + result.exit_code + " [action=" + action + "] " + output.slice(-1200));
      try { return JSON.parse(output); }
      catch { throw new Error("Invalid or truncated host JSON; no judgment or replay"); }
    }
  };
"""


def coordinator_source(root):
    return (
        r"""async (action = "next", worker = null, event = null, workerAgent = null) => {
"""
        + EXECUTE
        + r"""
  let suffix;
  if (action === "next") suffix = " --action router-next";
  else if (action === "resume") suffix = " --action coordinator-resume";
  else if (action === "finish") suffix = " --action coordinator-finish";
  else if (action === "park") {
    if (!worker || !event || !workerAgent) throw new Error("Exact created worker/window/agent required");
    suffix = " --action coordinator-park --worker " + quote(worker) + " --event " + quote(event)
      + " --worker-agent " + quote(workerAgent);
  }
  else {
    if (!worker || !event) throw new Error("Exact worker and first event required");
    if (!["launch","collect","recover"].includes(action)) throw new Error("Invalid coordinator operation");
    suffix = " --action " + ({launch:"router-launch",collect:"router-next",recover:"recover-evidence"}[action])
      + " --worker " + quote(worker) + " --event " + quote(event);
  }
  text(await execute(suffix));
}"""
    ).replace("PREFIX", json.dumps(prefix(root)))


def worker_source(root, worker_id, first_event, recovery_token=None):
    command = prefix(root) + " --worker " + shlex.quote(worker_id)
    return (
        (
            r"""async (decision = null, query = null) => {
"""
            + EXECUTE
            + r"""
  const recovery = RECOVERY;
  const key = "bounded_worker_view" + (recovery ? ":" + recovery : "");
  const old = load(key);
  const isQuery = query !== null;
  let packet;
  if (isQuery) {
    if (decision !== null || !old?.delivered || old.submission_uncertain || old.staged)
      throw new Error("Evidence queries require the exact ready, unsubmitted current view");
    packet = await execute(" --action evidence --event " + quote(old.event_id)
      + " --view-sha256 " + quote(old.view_sha256) + " --query-json " + quote(JSON.stringify(query)));
  } else if (decision !== null) {
    if (!old?.delivered || old.submission_uncertain) throw new Error("No complete prior delivery; do not judge/replay");
    store(key,{...old,delivered:false,submission_uncertain:true});
    const staged = await execute(" --action decide --event " + quote(old.event_id)
      + " --view-sha256 " + quote(old.view_sha256) + " --decision-json " + quote(JSON.stringify(decision)));
    if (staged.review_retired) {
      text({window_done:true,review_retired:true,event_id:old.event_id,decision_path:null,do_not_replay:true});
      store(key,{...old,delivered:false,window_done:true});
      return;
    }
    if (staged.needs_evidence_recovery) {
      text({needs_evidence_recovery:true,event_id:old.event_id,decision_path:null,physical_dispatch:false});
      store(key,{...old,delivered:false,evidence_recovery_needed:true});
      return;
    }
    store(key,{...old,delivered:false,staged:true,decision_path:staged.decision_path});
    const next = await execute(" --action await-next --event " + quote(old.event_id));
    if (next.window_done || next.finished || next.error) {
      text({window_done:true,finished:!!next.finished,error:next.error,
            budget_blocked:!!next.budget_blocked,evidence_blocked:!!next.evidence_blocked,
            event_id:old.event_id,decision_path:staged.decision_path,
            ...(next.coordinator_callback?{coordinator_callback:next.coordinator_callback}:{})});
      store(key,{...old,delivered:false,window_done:true});
      return;
    }
    packet = await execute(" --action view --event " + quote(next.next_event_id));
  } else {
    if (old?.submission_uncertain || old?.staged || old?.delivered || old?.evidence_recovery_needed)
      throw new Error("Do not repeat a view, staged submission or uncertain action");
    packet = await execute(" --action " + (recovery ? "recover-view" : "view") + " --event " + quote(FIRST)
      + (recovery ? " --recovery-token " + quote(recovery) : ""));
  }
  if (packet.review_retired) {
    text({...packet,window_done:true,do_not_replay:true});
    store(key,{...old,delivered:false,window_done:true});
    return;
  }
  if (packet.needs_evidence_recovery) {
    text(packet);
    store(key,{...old,delivered:false,evidence_recovery_needed:true});
    return;
  }
  if (packet.budget_blocked || packet.evidence_blocked) {
    text(packet);
    store(key,{...old,delivered:false,window_done:true});
    return;
  }
  if (packet.delivery_capacity_exceeded)
    throw new Error("Host delivery capacity exceeded: " + JSON.stringify(packet));
  const packets = [packet], receipt = packet.delivery;
  for (let part = 2; part <= receipt.parts; part++) {
    const page = await execute(" --action " + (receipt.supplement_id ? "evidence-page" : "page")
      + " --event " + quote(receipt.event_id) + " --page " + part
      + (receipt.supplement_id ? " --request-id " + quote(receipt.supplement_id) : ""));
    if (page.delivery.part !== part || page.delivery.view_sha256 !== receipt.view_sha256
        || page.delivery.supplement_id !== receipt.supplement_id)
      throw new Error("Delivery page binding mismatch");
    packets.push(page);
  }
  const last = packets[packets.length-1];
  if (!last.delivery.ready) throw new Error("Incomplete bounded packet");
  // Reconstruct internally: the actor keeps the established actor_view_v2
  // interface and never needs to assemble pages or interpret transport atoms.
  let visible = {};
  const strings = new Map();
  const put = (path,value) => {
    if (!path.length) { visible=value; return; }
    let node=visible;
    for (let i=0;i<path.length;i++) {
      const key=path[i];
      if (i===path.length-1) node[key]=value;
      else { if (node[key]===undefined || node[key]===null) node[key]=Number.isInteger(path[i+1])?[]:{}; node=node[key]; }
    }
  };
  for (const page of packets) for (const atom of page.values) {
    if (Object.hasOwn(atom,"value")) put(atom.path,atom.value);
    else {
      const key=JSON.stringify(atom.path);
      if (!strings.has(key)) strings.set(key,[]);
      strings.get(key).push(atom);
    }
  }
  for (const [key,parts] of strings) put(JSON.parse(key),JSON.parse(parts.sort((a,b)=>a.offset-b.offset).map(p=>p.string_json).join("")));
  const base=visible.event&&visible.path_encoding?.base;
  const modelImages=base?last.view_images.map(item=>{
    const value={...item,path:item.path.startsWith(base+"/")?"@run/"+item.path.slice(base.length+1):item.path};
    const sources=visible.input?.images||[];
    const index=Object.keys(value).length===3&&["path","camera","role"].every(k=>Object.hasOwn(value,k))?
      sources.findIndex(s=>{
        const preview=s.codex_preview||{};
        const path=Object.hasOwn(preview,"path")?preview.path:(s.path??null);
        return value.path===path&&value.camera===(s.camera??null)&&value.role===(s.role??null);
      }):-1;
    return index<0?value:{input_image:index};
  }):last.view_images;
  const completed={...visible,delivery:{...last.delivery,complete:true},view_images:modelImages};
  const serialized=JSON.stringify(completed);
  let bytes=0;
  for (const char of serialized) {
    const cp=char.codePointAt(0); bytes+=cp<128?1:cp<2048?2:cp<65536?3:4;
  }
  if (Array.from(serialized).length>80000 || bytes>100000)
    throw new Error("Complete view exceeds verified envelope");
  const outcomes = await Promise.allSettled(last.view_images.map(item=>tools.view_image({path:item.path,detail:"original"})));
  for (const outcome of outcomes) if (outcome.status !== "fulfilled") throw new Error("Image transport failed; no judgment");
  text(completed);
  for (const outcome of outcomes) image(outcome.value.image_url,"original");
  if (!isQuery) store(key,{event_id:receipt.event_id,view_sha256:receipt.view_sha256,delivered:true});
}"""
        )
        .replace("PREFIX", json.dumps(command))
        .replace("FIRST", json.dumps(first_event))
        .replace("RECOVERY", json.dumps(recovery_token))
    )
