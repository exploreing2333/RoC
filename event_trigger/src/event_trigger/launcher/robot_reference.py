"""On-demand own-robot geometry, never scene or object state."""

from copy import deepcopy
import hashlib
import json


LINKS = ("fl_link7", "fl_link8", "fr_link7", "fr_link8")


def normalize(request):
    from .evidence_api import _closed, _QueryError

    _closed(request, ("kind", "part", "links", "images"), ("kind",))
    part = request.get("part", "summary")
    links = request.get("links", list(LINKS))
    if (
        part not in ("summary", "anatomy")
        or type(request.get("images", False)) is not bool
        or not isinstance(links, list)
        or not links
        or len(set(links)) != len(links)
        or any(link not in LINKS for link in links)
    ):
        raise _QueryError(
            "invalid_robot_reference",
            "Choose summary or anatomy, named own-robot links, and optional images:boolean.",
        )
    return dict(
        kind="robot_reference",
        part=part,
        links=links,
        images=request.get("images", False),
    )


def read(bound, request):
    from .evidence_api import _inside

    root = bound["root"].resolve()
    agent = _inside(root, root / "episode/agent")
    resource = (
        "context/robot_tool_reference.json"
        if request["part"] == "summary"
        else "robot_tool_anatomy.json"
    )
    path = _inside(agent, agent / resource)
    value = json.loads(path.read_text())
    # Closed, static own-robot resources. Do not read arbitrary supplied paths.
    keys = (
        "schema",
        "frame",
        "reference_joint_m",
        "native_eef_to_nominal_center_m",
        "tool_forward_axis",
        "closing_axis",
        "interpretation",
        "note",
        "common_distal_transverse_interval_m",
        "common_distal_transverse_width_m",
    )
    data = {key: deepcopy(value[key]) for key in keys if key in value}
    body_keys = (
        "link",
        "reference_joint_m",
        "opening_axis_native",
        "enclosing_bounds_native_m",
        "distal_flat_inner_bounds_native_m",
        "mesh_convex_hull_bounds_match",
        "inward_mesh_triangles_native_m",
    )
    data["bodies"] = [
        {key: deepcopy(body[key]) for key in body_keys if key in body}
        for body in value["bodies"]
        if body["link"] in request["links"]
    ]
    data["reference_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data["measured_finger_joints_m"] = deepcopy(
        bound["view"]["input"].get("measured_finger_joints_m")
    )
    data["meaning"] = (
        "Static own-robot geometry plus current measured finger travel, when supplied. "
        "EEF, nominal center, enclosing bounds and actual contact surfaces are different. "
        "Use actual RGB for object contact; robot tracking is not task-effect evidence."
    )
    images = []
    if request["images"]:
        diagram = _inside(agent, agent / "context/tool_anatomy.png")
        images.append(
            dict(
                path=str(diagram),
                role="own_robot_reference",
                sha256=hashlib.sha256(diagram.read_bytes()).hexdigest(),
            )
        )
    return data, images, None
