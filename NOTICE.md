# Source attribution and license scope

RoC integration code and controller packaging are provided under the root MIT license. Existing copyright headers and third-party licenses retain their scope.

| Component | Source | Terms / status |
| --- | --- | --- |
| Event Trigger control and actor transport | GPT-as-Policy / Robodojo-derived implementation | MIT; preserved in `event_trigger/licenses/policy-agent-MIT.txt` |
| Video/action policy | FastWAM source implementation | MIT; original notice retained in `policy/LICENSE` |
| Visual backbone, VAE and text-encoder utilities | Wan / DiffSynth-derived code | Apache-2.0; see `policy/licenses/Apache-2.0.txt` |
| Rotation conversion utilities | PyTorch3D | BSD-3-Clause; see `policy/licenses/PyTorch3D-BSD.txt` |
| Training utilities bearing NVIDIA headers | NVIDIA | Apache-2.0; original file headers retained |
| Monitor backbone wrappers, collator and progress utilities | [Robometer](https://github.com/robometer/robometer) | Upstream README declares MIT; see the qualification below |

The monitor upstream README states that the project uses MIT, but its linked `LICENSE` file was unavailable when checked on 2026-12-07. The source snapshot also contained no license file. This release preserves attribution and records that declaration without inventing an upstream copyright notice. The upstream license text and ownership notice still need confirmation before treating the monitor distribution as cleared for publication. The root MIT license does not replace missing third-party terms.

Modified source has public `event_trigger`, `monitor` and `policy` namespaces, explicit external asset loading, portable dataset interfaces and no named-task adaptations. The release excludes all learned weights, optimizer state, datasets, training caches and benchmark environments. External models and data keep their own licensing requirements.

Website media retain their existing terms and are excluded from code-only distributions. Keeping upstream project names in this notice is attribution, not a runtime dependency.
