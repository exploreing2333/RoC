import hashlib
import shutil
from pathlib import Path


def prepare(role_file, skill_root):
    source = Path(role_file).parent
    context = Path(skill_root) / "context"
    receipts = []
    for name in ("read_evidence.py", "robot_tool_reference.json", "grasp_geometry.py"):
        path = source / "context" / name
        if path.is_file():
            destination = context / name
            shutil.copyfile(path, destination)
            receipts.append(
                dict(
                    file=name,
                    source=str(path),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    anatomy = next(
        (
            p / "robot_tool_anatomy.png"
            for p in (source, source.parent)
            if (p / "robot_tool_anatomy.png").is_file()
        ),
        None,
    )
    if anatomy is not None:
        shutil.copyfile(anatomy, context / "tool_anatomy.png")
        with (context / "eef_control.md").open("a") as stream:
            stream.write(
                "Own robot reference: context/tool_anatomy.png contains only finger and fixed-housing geometry, no object or trajectory. Follow its legend: opposing fingers close along local +/-y; the gray housing is fixed and is not an opposing finger. Reference opening is not the current gap; finger body extents and the red nominal center are not contact surfaces.\n"
            )
        receipts.append(
            dict(
                file="tool_anatomy.png",
                source=str(anatomy),
                sha256=hashlib.sha256(anatomy.read_bytes()).hexdigest(),
            )
        )
        raw_anatomy = anatomy.with_suffix(".json")
        if raw_anatomy.is_file():
            shutil.copyfile(raw_anatomy, context / "robot_tool_anatomy.json")
            receipts.append(
                dict(
                    file="robot_tool_anatomy.json",
                    source=str(raw_anatomy),
                    sha256=hashlib.sha256(raw_anatomy.read_bytes()).hexdigest(),
                )
            )
    return receipts
