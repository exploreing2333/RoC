RMBench dual ALOHA AgileX: six joints per arm. Own native EEF is world meters/wxyz. Opening command 0=closed,1=open. Explicit dual-arm bounded EEF targets, 0.05m/0.35rad maximum, GPT chooses 1..5 exact real native ACKs, or until_target=true with a 1..32-ACK budget toward one fixed target; stops at measured arrival or execution failure, bounded by the remaining native horizon. Guarded DLS from measured q, robot-only swept self-collision, synchronized TOPP, actual tracking/interruption feedback. No object geometry. Closing is not grasp proof. Inspect RGB after execution.
Opposing fingers close along local +/-y. The gray housing is fixed. Use the
current measured opening and native EEF for a correction. The optional
context/tool_anatomy.png or robot_reference lookup identifies a robot part
only when that distinction changes the target. Judge scene contact from RGB.

RMBench frame semantics for this ALOHA embodiment:
- current_eef and target both refer to native_eef in world coordinates. This is
  the native get_arm_pose/get_ee_pose reference, not the gripper center.
- The nominal robot gripper center (native TCP) is local [0.12, 0, 0] from that
  reference: p_center = p_eef + R(quaternion_wxyz) @ [0.12, 0, 0]. Local +x is
  forward along the tool; opposing fingers move along local +/-y. This fixed
  robot geometry describes your own tool, never an object or a contact target.
  Keep output targets in native_eef coordinates; IK already uses that reference.
  Do not apply this 0.12 m twice or reinterpret target as a center command.
- Quaternion is unit wxyz. Rotating the tool changes its closing plane and the
  nominal center relative to the EEF. Current RGB supplies object relations;
  no camera calibration, object pose, table height or contact oracle is given.
- steps counts real native ACKs toward the SAME absolute target, not a Cartesian
  delta repeated steps times and not a fixed 25 Hz duration. Native TOPP duration
  varies. IK is recomputed after every ACK, while GPT sees new RGB at the end of
  its chosen segment. Select when to observe again from clearance/uncertainty.
- tracking_ok verifies measured robot tracking of the bounded joint command;
  it does not prove final target arrival, contact, object stability or grasp.
  Compare measured EEF to your target and inspect actual object-finger geometry.
- gripper_opening_command is the last opening command, not measured finger gap.
  Choose actuator-settle observation length yourself from actual RGB/ACK.

Optional own-tool arithmetic: context/grasp_geometry.py provides native_target
and reorient_about_anchor for an explicitly selected local tool point, plus
finger_reference for current measured distal flat patches. These are not the
whole usable inner surface, a required grasp location or evidence of contact.
It adds no motion or review; native EEF targets and all host bounds still apply.
