"""Generate the torque-actuator variant of the Menagerie G1 MJX scene.

Design rule D4 (DESIGN.md): the canonical MJCF uses pure torque actuators
(``<motor>``, gear=1) so ``data.ctrl`` is exactly tau in N*m; all PD /
impedance behavior lives in the controller layer. The Menagerie
``g1_mjx.xml`` ships ``<position>`` servos (kp=75/20, kd=2) instead — with
those, ctrl=0 means "servo every joint to angle 0", which is not passive.

This script rewrites the ``<actuator>`` block to plain motors. Torque
clamping comes from the joint-level ``actuatorfrcrange`` already present in
the model (verified: MuJoCo clamps qfrc_actuator by jnt_actfrcrange when
jnt_actfrclimited). Any joint lacking it gets an explicit motor
``forcerange`` from the table in ``g1.xml``.

It also adds foot touch sensors (``left_foot_touch``/``right_foot_touch``) to
the scene wrapper, referencing the existing ``left_foot``/``right_foot``
sites already defined in ``g1_mjx.xml`` — the stock scene ships IMU-style
sensors (accelerometer, gyro, ...) but no contact sensors, and CLAUDE.md's
Robot contract requires touch/force sensors as the sole task-facing contact
channel (never raw contact arrays; see DESIGN.md).

Outputs (checked in, regenerate with: python robots/g1/make_torque_variant.py):
    robots/g1/menagerie/g1_mjx_torque.xml
    robots/g1/menagerie/scene_mjx_torque.xml
"""

from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

HERE = pathlib.Path(__file__).parent
MENAGERIE = HERE / "menagerie"


def _frcrange_table() -> dict[str, str]:
    """joint name -> 'lo hi' actuatorfrcrange, parsed from g1.xml."""
    table: dict[str, str] = {}
    root = ET.parse(MENAGERIE / "g1.xml").getroot()
    for joint in root.iter("joint"):
        name, rng = joint.get("name"), joint.get("actuatorfrcrange")
        if name and rng:
            table[name] = rng
    return table


def main() -> None:
    table = _frcrange_table()

    tree = ET.parse(MENAGERIE / "g1_mjx.xml")
    root = tree.getroot()

    # Which joints already carry a compiled-in force limit in g1_mjx.xml
    # (explicit attribute or class default)? Ask the compiled model.
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(MENAGERIE / "g1_mjx.xml"))
    limited = {
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(m.njnt)
        if m.jnt_actfrclimited[j]
    }

    # The stock left_foot/right_foot sites are tiny (5mm) spheres, sized for
    # use as precise kinematic reference points -- far smaller than the
    # actual foot-sole collision capsules (left/right_footN_collision, which
    # span roughly 6x8cm). A touch sensor's zone is the site's own geometry,
    # so left as-is it would almost never see the real ground contacts. Site
    # SIZE/TYPE doesn't affect site_pos/site_xmat (kinematic accessors), so
    # enlarging it into a box spanning the sole footprint is safe for any
    # other kinematic use of these sites and only changes sensor coverage.
    for site_name in ("left_foot", "right_foot"):
        site = next(s for s in root.iter("site") if s.get("name") == site_name)
        site.set("type", "box")
        site.set("size", "0.05 0.07 0.02")

    actuator = root.find("actuator")
    assert actuator is not None, "g1_mjx.xml has no <actuator> block"
    old = list(actuator)
    actuator.clear()
    for el in old:
        joint = el.get("joint")
        name = el.get("name") or joint
        assert joint is not None, f"actuator {name} has no joint transmission"
        motor = ET.SubElement(actuator, "motor", name=name, joint=joint, gear="1")
        if joint not in limited:
            if joint not in table:
                raise SystemExit(
                    f"No actuatorfrcrange for joint '{joint}' in g1_mjx.xml or g1.xml"
                )
            motor.set("forcerange", table[joint])

    ET.indent(tree)
    tree.write(MENAGERIE / "g1_mjx_torque.xml")

    scene_tree = ET.parse(MENAGERIE / "scene_mjx.xml")
    scene_root = scene_tree.getroot()
    include = scene_root.find("include")
    assert include is not None and include.get("file") == "g1_mjx.xml"
    include.set("file", "g1_mjx_torque.xml")

    sensor = ET.SubElement(scene_root, "sensor")
    ET.SubElement(sensor, "touch", name="left_foot_touch", site="left_foot")
    ET.SubElement(sensor, "touch", name="right_foot_touch", site="right_foot")

    ET.indent(scene_tree)
    scene_tree.write(MENAGERIE / "scene_mjx_torque.xml")
    print("wrote g1_mjx_torque.xml and scene_mjx_torque.xml (+ foot touch sensors)")


if __name__ == "__main__":
    main()
