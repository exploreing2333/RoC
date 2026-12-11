"""Use the same verified actor view for host-driven, persistent Codex turns.

The host, not the model, waits between actual events. This adapter changes only
delivery: the original DecisionTicket still validates and binds every output.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .local_channel import atomic
from .path_presentation import compact
from .presentation import present


FINAL_CONTRACT = (
    'For this host-driven interface, finish with exactly {"decision":{...}}. '
    "The inner object follows decision_contract. Do not invoke actor/helper, "
    "wait for robot execution, or start another controller. The host executes "
    "only after this turn finishes and delivers the next real event in this "
    "same conversation. Evidence and analysis tools remain available. "
    "Host validation and exact-candidate binding remain authoritative."
)


READER_CONTRACT = dict(
    structured_tool="read_evidence({selections:[...]}) returns one JSON text object "
    "{records,image_paths}. Parse once and display every image_path with "
    "view_image and image in the same exec, following the tool description. "
    "No image bytes belong in text. Reuse paths after display errors.",
    eef_fields=["before_eef", "after_eef"],
    scale_choices=[1, 2, 3, 4],
    command_argv=[
        "<python_executable>",
        "<reader_path>",
        "<same-episode JSON path>",
        "--batch",
        "<JSON array of selections>",
    ],
    selection_keys=[
        "pointer",
        "index",
        "acks",
        "steps",
        "arm",
        "fields",
        "camera",
        "stride",
        "strip",
        "crop",
        "scale",
    ],
    selection_example=dict(
        steps=[1, 2], camera="cam_high", strip="scratch/chosen_frames.png"
    ),
    output="One JSON value on stdout. --batch returns an ARRAY in request order; "
    "a single selection returns an object. Shell stderr may precede it in "
    "exec_command.output. Parse the complete JSON line, including its opening "
    "square bracket for an array; do not slice from the first opening brace.",
    images="Each batch item with a non-null image_path is ready for view_image. "
    "Use the returned path. A parse/display error does not require rerunning "
    "the query: reuse the already returned output or generated file paths.",
    access="The actor chooses steps, inclusive ACK ranges, fields, cameras and crops. "
    "Batching is optional. No frame quota or extra motion authority is imposed.",
)


class EventPresentation:
    """A committed delivery cache; no model request or robot action here."""

    def __init__(self, root, *, path_root=None, continuous=False):
        self.root = Path(root)
        self.path_root = Path(path_root) if path_root else None
        self.serial = 0
        self.pending = None
        self.continuous = continuous

    def prepare(self, inputs, schema, *, step_id, request_id, generation=0):
        if self.pending is not None:
            raise RuntimeError("The previous event delivery has no confirmed receipt")
        data = json.loads(inputs[0]["text"])
        if (
            isinstance(data.get("evidence_access"), dict)
            and "evidence_ref" not in data["evidence_access"]
        ):
            # The continuous actor has the typed reader. Expose the shell CLI guide
            # only on the interface that may need shell-based delivery.
            reader = (
                dict(structured_tool=READER_CONTRACT["structured_tool"])
                if self.continuous
                else READER_CONTRACT
            )
            data["evidence_access"] = dict(
                data["evidence_access"], reader_contract=reader
            )
        for item in inputs[1:]:
            if item.get("type") == "text":
                data["validation_correction"] = item["text"]
        images = [deepcopy(item) for item in inputs if item.get("type") == "image"]
        descriptors = [
            item
            for item in data.get("images", [])
            if type(item.get("attachment_index")) is int
            and 1 <= item["attachment_index"] <= len(images)
        ]
        if [item["attachment_index"] for item in descriptors] != list(
            range(1, len(images) + 1)
        ):
            raise ValueError(
                "Actor view image descriptors differ from actual attachments"
            )
        event_id = f"local-{self.serial:04d}"
        self.serial += 1
        folder = self.root / "events" / event_id
        atomic(folder / "input.json", data)
        atomic(folder / "schema.json", schema)
        event = dict(
            event_id=event_id,
            index=self.serial - 1,
            step_id=step_id,
            request_id=request_id,
            input_path=str(folder / "input.json"),
            schema_path=str(folder / "schema.json"),
            context_generation=generation,
            input_sha256=hashlib.sha256(
                (folder / "input.json").read_bytes()
            ).hexdigest(),
        )
        atomic(folder / "event.json", event)
        raw = dict(
            event=event,
            input=data,
            decision_schema=deepcopy(schema),
            context_generation=generation,
            view_images=deepcopy(descriptors),
        )
        rendered = present(self.root, raw)
        visible = {
            key: rendered[key]
            for key in (
                "input",
                "decision_contract",
                "standing_context",
                "types_added",
                "presentation_guide",
                "current_review",
            )
            if key in rendered
        }
        # Only the outer transport envelope differs from the local actor. The
        # modes/types/native constraints decoded by present remain identical.
        visible["decision_contract"]["submit"] = (
            'Final {"decision":{mode,...chosen fields}}; host supplies envelope identities.'
        )
        guide = FINAL_CONTRACT
        if self.continuous:
            from event_trigger.policy_agent.robodojo.skill.decision_tool import GUIDE

            guide = GUIDE
            visible["decision_contract"]["submit"] = (
                "submit_decision({request_id: input.request_id, decision: {mode,...chosen fields}}); inspect returned actual feedback before deciding again."
            )
        if "presentation_guide" in visible:
            visible["presentation_guide"] = (
                guide
                + " "
                + visible["presentation_guide"].replace(
                    "Submit helper({mode,...chosen fields});",
                    "Submit the inner decision object;",
                )
            )
        if self.path_root is not None:
            visible = compact(visible, self.path_root)
        self.pending = (folder, event)
        atomic(folder / "model_input.json", visible)
        return [
            dict(type="text", text=json.dumps(visible, separators=(",", ":"))),
            *images,
        ]

    def commit(self):
        """Call only after the provider has accepted this exact turn input."""
        if self.pending is None:
            raise RuntimeError("No event presentation pending")
        folder, event = self.pending
        atomic(
            folder / "delivered.json",
            dict(
                event_id=event["event_id"],
                input_sha256=event["input_sha256"],
                context_generation=event["context_generation"],
            ),
        )
        present(self.root, dict(finished=True))
        self.pending = None

    def retire(self):
        """A confirmed context retirement is not successful transport."""
        if self.pending is not None:
            folder, event = self.pending
            atomic(
                folder / "retired.json",
                dict(event_id=event["event_id"], physical_actions=0),
            )
        self.pending = None
