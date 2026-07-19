"""Generate the torque-actuator variant of the Menagerie G1-with-hands MJX
scene, for the grasp reference task (DESIGN.md section 10b).

Same rationale as ``make_torque_variant.py`` (D4): pure torque actuators
(``<motor>``, gear=1) so ``data.ctrl`` is exactly tau in N*m; PD/impedance
behavior lives in the controller layer, never the model. Unlike the 29-DoF
conversion, every joint in ``g1_with_hands.xml`` already carries an explicit
``actuatorfrcrange`` on the ``<joint>`` tag itself (verified: all 43 non-free
joints, no ``g1.xml``-style fallback table needed) -- the script asserts
this rather than silently trusting it.

Also converts the 4 shoulder self-collision proxy geoms (small cylinders,
``class="collision"``, unrelated to hand/object grasp contact) from
``type="cylinder"`` to ``type="capsule"``: the installed mujoco-mjx
``impl='jax'`` backend raises ``NotImplementedError: (CYLINDER, MESH)
collisions not implemented`` for this model (DESIGN.md sec 3's documented
jax-impl collision-primitive limits), and capsule is the standard,
already-proven-compatible substitute used throughout this project for
coarse collision proxies -- geometrically near-identical for this purpose
(same radius; a capsule's hemispherical caps make the coarse shoulder
proxy marginally longer, immaterial for self-collision avoidance).

Also adds:
- ``left_palm``/``right_palm`` sites on the wrist_yaw_link bodies, at the
  same local offset (``0.08 0 0``) as the no-hands ``g1_mjx.xml`` variant,
  for effector-task/OSC compatibility with the existing reach/walk_hold
  convention.
- Fingertip touch sensor sites on the thumb/middle/index tip links, placed
  at each tip's own collision-mesh centroid (queried from the compiled
  model, not guessed) so the sensor zone actually overlaps the real contact
  geometry -- the exact class of bug Phase 1's foot-sensor fix addressed.

Also disables SELF-collision (``contype=conaffinity=0``) for every
collision-class geom NOT in the feet/ankles or hands/wrists -- i.e. legs
(above the ankle), torso, waist, head, and arms (above the wrist) never
participate in ANY collision (self or ground) at all, only feet (ground
contact, locomotion) and hands (grasp contact) do. This is a measured,
not guessed, fix: with full self-collision across this model's ~86 mesh
geoms, a single ``mjx.forward`` call under ``impl='jax'`` took OVER TWO
HOURS to JIT-compile (killed before completion, twice); with only the
~30 feet+hand geoms left collision-active, the identical call compiles
and runs in ~90 SECONDS. None of the pruned pairs (e.g. elbow-vs-torso)
are reward/termination-relevant for either reference task this asset
serves (locomotion needs foot-ground contact; grasp needs hand-object
contact) -- this mirrors the standard MJX-based-project practice of
disabling non-essential whole-body self-collision for exactly this
compile-cost reason, not a correctness compromise.

Also clips the ``stand`` keyframe's ``left``/``right_hand_thumb_1_joint``
qpos values (authored as +/-1.05, presumably a rounded pi/3) back inside
their declared range (+/-1.0472 = pi/3 exactly): the Menagerie asset's own
keyframe overshoots its own joint's own declared range by ~0.003 rad, which
``Robot.build`` correctly refuses as an invalid default pose. This is
upstream authoring imprecision, not a real robot-morphology bug worth
chasing further, and any policy-facing use of ``default_qpos`` requires it
to be within joint limits by construction.

Outputs (checked in, regenerate with: python robots/g1/make_hands_torque_variant.py):
    robots/g1/menagerie/g1_with_hands_torque.xml
    robots/g1/menagerie/scene_with_hands_torque.xml
"""

from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).parent
MENAGERIE = HERE / "menagerie"

# (link body name, sensor name) for each fingertip we want to sense contact
# on, per hand. Positions/sizes are read off the compiled model's own
# collision-geom centroid + bounding radius for that body (queried below),
# not hardcoded -- see _fingertip_site_specs.
_FINGERTIPS = (
    "hand_thumb_2_link",
    "hand_middle_1_link",
    "hand_index_1_link",
)
_SIDES = ("left", "right")

# Bodies that KEEP self/ground collision active. Everything else (legs above
# the ankle, torso, waist, head, arms above the wrist) gets contype=conaffinity=0.
# - "_ankle_pitch_link" / "_ankle_roll_link": ground contact for standing/locomotion.
# - "_wrist_yaw_link": hosts the palm site/collision proxy.
# - "_hand_": every finger segment (thumb 0/1/2, middle 0/1, index 0/1), both
#   sides -- substring match, not just the 3 fingertip-sensor links, so the
#   whole hand can physically contact/wrap an object, not just its tips.
_KEEP_COLLISION_SUBSTR = ("_ankle_pitch_link", "_ankle_roll_link", "_wrist_yaw_link", "_hand_")


def _prune_self_collision(root: ET.Element) -> int:
    """Disable contype/conaffinity for every collision-class geom on a body
    not in _KEEP_COLLISION_SUBSTR. See module docstring for why (a >2h JIT
    compile with full self-collision, ~90s with this pruning)."""
    n_disabled = 0
    for body in root.iter("body"):
        name = body.get("name") or ""
        if any(s in name for s in _KEEP_COLLISION_SUBSTR):
            continue
        for geom in body.findall("geom"):
            if geom.get("class") == "visual":
                continue  # already contype=conaffinity=0 by default, untouched
            if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
                continue
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            n_disabled += 1
    return n_disabled


def _fingertip_site_specs(m: mujoco.MjModel) -> dict[str, tuple[np.ndarray, float]]:
    """body name -> (local site pos, sphere radius) from that body's own
    collision geom (mesh centroid + bounding-sphere radius, shrunk slightly
    so the sensor sits inside the mesh rather than floating past the tip)."""
    specs: dict[str, tuple[np.ndarray, float]] = {}
    for side in _SIDES:
        for tip in _FINGERTIPS:
            body_name = f"{side}_{tip}"
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                raise SystemExit(f"body '{body_name}' not found in g1_with_hands.xml")
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid]
            if not geoms:
                raise SystemExit(f"body '{body_name}' has no geoms")
            g = geoms[0]  # visual/collision pair share the same mesh pose; either works
            specs[body_name] = (m.geom_pos[g].copy(), float(m.geom_rbound[g]) * 0.6)
    return specs


def main() -> None:
    mj_model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "g1_with_hands.xml"))
    fingertip_specs = _fingertip_site_specs(mj_model)

    tree = ET.parse(MENAGERIE / "g1_with_hands.xml")
    root = tree.getroot()

    # -- 0. shoulder self-collision cylinders -> capsules (jax-impl limit) -
    n_converted = 0
    for geom in root.iter("geom"):
        if geom.get("type") == "cylinder":
            geom.set("type", "capsule")
            n_converted += 1
    assert n_converted == 4, f"expected exactly 4 cylinder geoms, converted {n_converted}"

    # -- 0b. prune self-collision outside feet/hands (JIT compile-time fix) --
    n_disabled = _prune_self_collision(root)
    assert n_disabled > 0, "expected at least some non-foot/hand geoms to prune"

    # -- 1. actuators: position servos -> pure torque motors -------------
    actuator = root.find("actuator")
    assert actuator is not None, "g1_with_hands.xml has no <actuator> block"
    old = list(actuator)
    actuator.clear()
    joints_by_name = {j.get("name"): j for j in root.iter("joint")}
    for el in old:
        joint = el.get("joint")
        name = el.get("name") or joint
        assert joint is not None, f"actuator {name} has no joint transmission"
        jnt_el = joints_by_name.get(joint)
        assert jnt_el is not None, f"actuator '{name}' references unknown joint '{joint}'"
        frcrange = jnt_el.get("actuatorfrcrange")
        assert frcrange is not None, (
            f"joint '{joint}' has no actuatorfrcrange attribute -- "
            "this script assumes every joint declares one explicitly"
        )
        ET.SubElement(actuator, "motor", name=name, joint=joint, gear="1", forcerange=frcrange)

    # -- 2. palm sites (effector-task convention, matches g1_mjx.xml) ----
    for side in _SIDES:
        wrist = next(b for b in root.iter("body") if b.get("name") == f"{side}_wrist_yaw_link")
        ET.SubElement(wrist, "site", name=f"{side}_palm", pos="0.08 0 0", size="0.01")

    # -- 3. fingertip touch-sensor sites ----------------------------------
    sensor_names = []
    for body_name, (pos, radius) in fingertip_specs.items():
        body_el = next(b for b in root.iter("body") if b.get("name") == body_name)
        site_name = f"{body_name}_touch"
        ET.SubElement(
            body_el, "site", name=site_name,
            pos=" ".join(f"{v:.6f}" for v in pos), size=f"{radius:.6f}",
        )
        sensor_names.append(site_name)

    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    for site_name in sensor_names:
        ET.SubElement(sensor, "touch", name=f"{site_name}_sensor", site=site_name)

    # -- 4. clip the "stand" keyframe into each joint's own declared range --
    key_el = next(k for k in root.iter("key") if k.get("name") == "stand")
    qpos = [float(v) for v in key_el.get("qpos").split()]
    eps = 1e-6
    for name in ("left_hand_thumb_1_joint", "right_hand_thumb_1_joint"):
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        adr = int(mj_model.jnt_qposadr[jid])
        lo, hi = mj_model.jnt_range[jid]
        qpos[adr] = float(np.clip(qpos[adr], lo + eps, hi - eps))
    key_el.set("qpos", " ".join(f"{v:.6g}" for v in qpos))

    ET.indent(tree)
    tree.write(MENAGERIE / "g1_with_hands_torque.xml")

    scene_tree = ET.parse(MENAGERIE / "scene_with_hands.xml")
    scene_root = scene_tree.getroot()
    include = scene_root.find("include")
    assert include is not None and include.get("file") == "g1_with_hands.xml"
    include.set("file", "g1_with_hands_torque.xml")
    ET.indent(scene_tree)
    scene_tree.write(MENAGERIE / "scene_with_hands_torque.xml")
    print(
        "wrote g1_with_hands_torque.xml and scene_with_hands_torque.xml "
        f"(+ {len(sensor_names)} fingertip touch sensors + palm sites, "
        f"{n_disabled} self-collision geoms pruned)"
    )


if __name__ == "__main__":
    main()
