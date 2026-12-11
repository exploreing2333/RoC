"""Publish self-contained robot arithmetic references in the actor workspace."""

from pathlib import Path


def copy_robot_references(agent_root, destination):
    agent_root, destination = Path(agent_root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    api = agent_root / "robodojo/robodojo_server"
    sources = {
        name: api / name
        for name in (
            "kinematics.py",
            "validation.py",
            "action_edit_kinematics.py",
            "gate_assessment.py",
        )
    }
    sources["control.py"] = agent_root / "robot_control/control.py"
    for name, path in sources.items():
        content = path.read_text()
        imports = {
            "from ..robodojo_server.action_edit_kinematics import pose, transform": "from .action_edit_kinematics import pose, transform",
            "from ..robodojo.robodojo_server.action_edit_kinematics import pose, transform": "from .action_edit_kinematics import pose, transform",
        }
        for source, target in imports.items():
            content = content.replace(source, target)
        for dependency, symbols in (
            ("action_edit_kinematics", "pose, transform"),
            ("action_edit_kinematics", "edited_targets"),
            ("gate_assessment", "validate_assessment"),
        ):
            statement = f"from .{dependency} import {symbols}"
            replacement = (
                f"try:\n    {statement}\n"
                f"except ImportError:\n    from {dependency} import {symbols}"
            )
            content = content.replace(statement, replacement)
        (destination / name).write_text(content)
    (destination / "__init__.py").write_text(
        '"""Own-robot FK, control and command-validation references."""\n'
    )
