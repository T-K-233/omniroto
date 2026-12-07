#!/usr/bin/env python3
"""Write the joint limits of a URDF into an MJCF.

    write_urdf_limits.py MJCF URDF

Every hinge joint of the MJCF takes the ``<limit lower upper>`` of the URDF joint of the same name as its ``range``, and
gets ``<numeric name="velocity_limit/<joint>" data="..."/>``, the ``<limit velocity>`` (rad/s), in one ``<custom>``
block before ``</mujoco>``; every value keeps its URDF text. The block replaces an existing one of velocity_limit
numerics, and velocity_limit numerics in any other layout are an error. A hinge without a ``range`` attribute in the
MJCF, or without a URDF lower, upper or velocity limit, is an error.
"""
import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from roto.kin import VELOCITY_LIMIT_PREFIX

BLOCK = re.compile(r'  <custom>\n(?:    <numeric name="' + re.escape(VELOCITY_LIMIT_PREFIX)
                   + r'[^\n]*\n)*  </custom>\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mjcf")
    ap.add_argument("urdf")
    args = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(args.mjcf)
    urdf = {j.get("name"): j.find("limit") for j in ET.parse(args.urdf).getroot().iter("joint")}
    text = BLOCK.sub("", Path(args.mjcf).read_text())
    if VELOCITY_LIMIT_PREFIX in text:
        raise SystemExit(f"{args.mjcf}: velocity_limit numerics outside a <custom> block of this tool's layout")
    lines = []
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = model.joint(j).name
        lim = urdf.get(name)
        lo, hi, v = (None, None, None) if lim is None else (lim.get("lower"), lim.get("upper"), lim.get("velocity"))
        if None in (lo, hi, v):
            raise SystemExit(f"{args.urdf} has no lower, upper and velocity limit for the hinge {name}")
        text, n = re.subn(r'(<joint name="' + re.escape(name) + r'"[^>]*?\brange=")[^"]*(")', rf"\g<1>{lo} {hi}\g<2>",
                          text)
        if n != 1:
            raise SystemExit(f"{args.mjcf}: the hinge {name} has {n} range attributes")
        lines.append(f'    <numeric name="{VELOCITY_LIMIT_PREFIX}{name}" data="{v}" />\n')
    head, tail = text.rsplit("</mujoco>", 1)
    Path(args.mjcf).write_text(head + "  <custom>\n" + "".join(lines) + "  </custom>\n</mujoco>" + tail)
    print(f"{args.mjcf}: {len(lines)} joint ranges and velocity limits from {args.urdf}")


if __name__ == "__main__":
    main()
