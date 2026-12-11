"""Single-attempt accounting for the coordinator and all decision workers."""

import fcntl
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

from .local_channel import atomic
from .session_usage import SessionUsage, KEYS, CAMEL


class DelegatedUsage:
    def __init__(self, root):
        self.root = Path(root)

    def refresh(self):
        directory = self.root / "delegation"
        directory.mkdir(exist_ok=True)
        with (directory / "usage.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Existing native-host collector checks death without a model poll.
            if not any(
                (self.root / n).exists()
                for n in ("result.json", "cancel_requested.json")
            ):
                from .delegation import process_alive

                router = directory / "router/process.json"
                if (
                    router.exists()
                    and not (directory / "router/result.json").exists()
                    and not (directory / "evidence_blocked.json").exists()
                    and not process_alive(json.loads(router.read_text()))
                ):
                    failure = dict(
                        error="Owning episode router disappeared", replay_allowed=False
                    )
                    atomic(self.root / "delegation_failure.json", failure)
                for process_file in (directory / "workers").glob("*/pump_process.json"):
                    slot = process_file.parent
                    if not (slot / "pump_result.json").exists() and not process_alive(
                        json.loads(process_file.read_text())
                    ):
                        failure = dict(
                            error="Owning background pump disappeared",
                            worker_id=slot.name,
                            replay_allowed=False,
                        )
                        atomic(slot / "pump_failure.json", failure)
                        atomic(self.root / "delegation_failure.json", failure)
            agents, responses, snapshots = [], {}, {k: 0 for k in KEYS}
            compactions, finished = 0, None
            for binding_path in sorted(
                (directory / "agents").glob("*/actor_binding.json")
            ):
                slot = binding_path.parent
                binding = json.loads(binding_path.read_text())
                SessionUsage(slot).refresh()
                snapshot = json.loads(
                    (slot / "controller_token_usage.json").read_text()
                )
                actual_finished = snapshot.get("actor_finished_at")
                if binding["role"] == "coordinator":
                    from .coordinator_lifecycle import effective_finished

                    snapshot["actor_finished_at"] = effective_finished(
                        self.root, binding, actual_finished
                    )
                for key in KEYS:
                    snapshots[key] += snapshot["usage"].get(key, 0)
                compactions += snapshot.get("context_compaction_generation", 0)
                if binding["role"] == "coordinator":
                    finished = snapshot.get("actor_finished_at")
                own_responses = 0
                journal = slot / "provider_token_events.jsonl"
                if journal.exists():
                    for line in journal.read_text().splitlines():
                        row = json.loads(line)
                        identity, usage = row["response_id"], row["usage"]
                        if not usage or not isinstance(usage.get("total_tokens"), int):
                            raise ValueError(
                                "Provider response has no actual token usage"
                            )
                        canonical = {k: usage.get(k, 0) for k in KEYS}
                        if (
                            identity in responses
                            and responses[identity]["usage"] != canonical
                        ):
                            raise ValueError(
                                "Conflicting usage for the same provider response"
                            )
                        responses[identity] = dict(
                            response_id=identity,
                            usage=canonical,
                            thread_id=binding["thread_id"],
                            role=binding["role"],
                            timestamp=row["timestamp"],
                        )
                        own_responses += 1
                agents.append(
                    dict(
                        thread_id=binding["thread_id"],
                        role=binding["role"],
                        worker_id=binding.get("worker_id"),
                        available=snapshot["available"],
                        usage=snapshot["usage"],
                        provider_responses=own_responses,
                        compactions=snapshot.get("context_compaction_generation", 0),
                        actor_finished_at=snapshot.get("actor_finished_at"),
                        last_public_final_at=actual_finished,
                        last_usage=json.loads(
                            (slot / "usage_cursor.json").read_text()
                        ).get("provider_latest"),
                    )
                )
            # Response IDs prevent ancestor/descendant export overlap being billed
            # twice. Cumulative snapshots are kept for independent reconciliation.
            assigned_workers = {
                p.name for p in (directory / "workers").glob("worker-*")
            }
            bound_workers = {
                a["worker_id"] for a in agents if a["role"] == "decision_worker"
            }
            unbound_workers = sorted(assigned_workers - bound_workers)
            complete = (
                bool(agents)
                and not unbound_workers
                and all(a["provider_responses"] > 0 for a in agents)
            )
            usage = (
                {k: sum(r["usage"][k] for r in responses.values()) for k in KEYS}
                if complete
                else snapshots
            )
            if usage["total_tokens"] != usage["input_tokens"] + usage["output_tokens"]:
                raise ValueError("Delegated episode token totals are inconsistent")
            if (
                usage["cached_input_tokens"] > usage["input_tokens"]
                or usage["reasoning_output_tokens"] > usage["output_tokens"]
            ):
                raise ValueError("Token subset exceeds its parent category")
            report = dict(
                updated_at=datetime.now(timezone.utc).isoformat(),
                reported_through=max(
                    (r["timestamp"] for r in responses.values()), default=None
                ),
                available=any(a["available"] for a in agents),
                usage=usage,
                measurement="Unique provider response usage"
                if complete
                else "Per-thread cumulative snapshots; provider reconciliation pending",
                provider_response_accounting_complete=complete,
                unbound_workers=unbound_workers,
                unregistered_worker_cost_unknown=bool(unbound_workers),
                provider_response_count=len(responses),
                agents=agents,
                cumulative_snapshot_sum=snapshots,
                snapshot_minus_unique_tokens=snapshots["total_tokens"]
                - sum(r["usage"]["total_tokens"] for r in responses.values()),
                actor_finished_at=finished,
                context_compaction_generation=compactions,
                scope="This attempt only: persistent coordinator plus every registered decision worker",
                notes=[
                    "Cached input is included in input; reasoning is included in output.",
                    "No retired episode attempt or development conversation is included.",
                    "Worker rotation is not model compaction.",
                ],
            )
            atomic(self.root / "controller_token_usage.json", report)
            atomic(directory / "usage.json", report)
            # Public numeric-only audit; never export transcript or reasoning.
            content = "".join(
                json.dumps(row, sort_keys=True) + "\n" for row in responses.values()
            )
            target = self.root / "provider_token_events.jsonl"
            temporary = target.with_suffix(".pending")
            temporary.write_text(content)
            temporary.replace(target)
            return dict(
                total={CAMEL[k]: v for k, v in usage.items()},
                last={},
                contextCompactionGeneration=compactions,
            )
