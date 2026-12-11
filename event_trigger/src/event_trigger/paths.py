from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = (
    _SOURCE_ROOT
    if (_SOURCE_ROOT / "skills/hybrid-policy/SKILL.md").is_file()
    else Path(sys.prefix) / "share/event-trigger"
)
AGENT_ROOT = Path(__file__).resolve().parent / "policy_agent"
SKILL_ROOT = PROJECT_ROOT / "skills/hybrid-policy"
