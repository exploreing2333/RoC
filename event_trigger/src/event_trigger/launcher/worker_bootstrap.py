"""One bootstrap template shared by production and read-only model preflights."""

import json


def script(command):
    return (
        '// @exec: {"max_output_tokens":32000,"yield_time_ms":60000}\n'
        "let r = await tools.exec_command({cmd:"
        + json.dumps(command)
        + ",max_output_tokens:8000,yield_time_ms:10000});\n"
        'let output = r.output || "";\n'
        "while (!Number.isInteger(r.exit_code)) {\n"
        '  if (!Number.isInteger(r.session_id)) throw new Error("Missing bootstrap receipt; no replay");\n'
        '  r = await tools.write_stdin({session_id:r.session_id,chars:"",yield_time_ms:10000,max_output_tokens:8000});\n'
        '  output += r.output || "";\n'
        "}\n"
        'if (r.exit_code !== 0) throw new Error("Bootstrap command failed; no replay: " + output.slice(-1000));\n'
        "// JSON parsing rejects actual clipping; helper source may itself contain warning-check literals.\n"
        "const source = JSON.parse(output).source;\n"
        'if (typeof source !== "string") throw new Error("Missing bootstrap source; no replay");\n'
        'store("worker_helper",source);\n'
        "await eval(source)();"
    )


def task(command):
    return (
        "You are the decision worker for the current committed subtask occurrence, responsible for its judgments, corrections, takeover, completion and handback under the original schema. "
        "Write public reasons, assessments and notes in English; preserve provider subtask labels and protocol identifiers verbatim. "
        "Do not create other agents or API clients, read source code, other episodes, GT, rewards, calibration, depth or future simulation, or compact proactively. "
        "Your first functions.exec must use the complete code below, including its first-line 32k pragma. "
        "32k is the outer functions.exec delivery budget; the inner 8000 only reads helper source and cannot replace the outer setting. "
        "The first packet contains complete state and images: set the outer budget before reading it, without waiting for worker_policy inside it. "
        "Use the same 32k pragma for every subsequent functions.exec and call only the stored helper. "
        "If functions.exec returns a running cell, functions.wait must use that same cell with yield_time_ms:300000 and max_tokens:32000; it returns as soon as the event is ready. "
        "Continue waiting on that cell when no result arrives; do not poll at1000/10000ms, restart the helper or resend a decision. "
        "A service interruption may clear tool store. If an actual call reports TypeError: eval(...) is not a function, "
        "this is a helper-binding fault, not an action outcome or visual uncertainty: final needs_evidence with the current event_id and actual error. "
        "The same coordinator will provide the original worker with the official read-only helper reload for its current ticket; never replay an old decision or open another worker. "
        "helper(complete_decision) submits and waits for the next complete view; helper(null,query) requests read-only evidence. "
        "Continue judging throughout the window. Preserve visual uncertainty as uncertain in the original assessment and finish the original schema judgment; uncertainty cannot justify final or suspension. "
        "Final only a brief structured status on window_done, finished, a real fatal error or an actual tool-delivery fault. "
        "Do not final after each review or send judgment text/images to the parent. "
        "The first-view worker_policy provides the other fixed delivery rules; current_review summarizes the current stage and field applicability.\n"
        "Remain until the old subtask outcome and suitable successor commit through the original semantic transaction, then finish before any new-subtask action. "
        "A subtask is one committed occurrence; an identically named successor still gets a new worker and its own independently executed action. "
        "Global repetitions may accumulate across repeated single occurrences: never rewrite a valid single-occurrence goal into multiple repetitions or merge successors for that reason. "
        "Keep ordinary action reasoning on this local goal and its actual outcome. The coordinator retains brief ordered global progress; "
        "use the supplied committed memory and occurrence receipts when judging successor suitability, without recounting the whole task on every local review. "
        "A terminal proposal still requires the original whole-task completion judgment and historical evidence, including unverified prior outcomes. "
        "Choose evidence ranges, ACKs, cameras, crops and action fields yourself, without forced batches, groups or image-count limits.\n"
        "```javascript\n" + script(command) + "\n```"
    )
