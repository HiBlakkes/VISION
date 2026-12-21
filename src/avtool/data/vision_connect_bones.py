"""Point bones at their children (VISION Tools).

A glTF file stores joint positions only, so Blender has to guess where each bone ends.  This
script moves every bone's tail onto its main child and rewrites the animation keys so that the
character moves exactly as before.  Joint positions, names and weights do not change, and the
result still imports into VISION.

Use: import your .glb files (mesh, animation or skeleton), open Blender's Scripting tab, open this
file and press Run Script.  It works on every armature in the scene.  Run it after importing
everything: an animation imported later has not been converted.  (Running it again is harmless.)

"Connected" is deliberately left off: connected bones cannot move on their own, and the game's
animations move some bones (hips, for one).
"""
import bpy
from mathutils import Matrix, Quaternion, Vector

DONE = "vision_connected"     # marks armatures and actions already converted
NEAR = 0.01                   # metres: a child this close does not give a direction


def _subtree(bone):
    return 1 + sum(_subtree(c) for c in bone.children)


def _candidates(bone, head):
    """(position, size) of the children a bone can point at, looking through coincident ones."""
    out = []
    for c in bone.children:
        if (c.head - head).length > NEAR:
            out.append((c.head.copy(), _subtree(c)))
        else:
            out += _candidates(c, head)
    return out


def _retail(arm):
    """Set the tails (edit mode).  Parents are handled before their children."""
    bones = arm.data.edit_bones
    order = []

    def walk(b):
        order.append(b)
        for c in b.children:
            walk(c)
    for b in bones:
        if b.parent is None:
            walk(b)
    for b in bones:
        b.use_connect = False
    scale = 1.0 / max(abs(arm.matrix_world.to_scale().x), 1e-6)      # NEAR is in metres
    for b in order:
        old_z = b.z_axis.copy()
        found = _candidates(b, b.head)
        if found:
            biggest = max(s for _p, s in found)
            best = [p for p, s in found if s >= 0.8 * biggest]
            tail = sum(best, Vector()) / len(best)
            if (tail - b.head).length <= NEAR:                       # e.g. two opposite children
                tail = max(best, key=lambda p: (p - b.head).length)
        else:                                                        # an end bone follows its parent
            d = (b.parent.tail - b.parent.head).normalized() if b.parent else Vector((0, 0, 1))
            n = min(max(b.parent.length * 0.5, 0.01 * scale), 0.04 * scale) if b.parent else 0.05 * scale
            tail = b.head + d * n
        b.tail = tail
        b.align_roll(old_z)


def _fcurves(action):
    """Every F-curve collection of an action (old and layered actions)."""
    layers = getattr(action, "layers", None)
    if layers:
        return [bag.fcurves for layer in layers for strip in layer.strips for bag in strip.channelbags]
    return [action.fcurves]


def _write(curves, path, index, group, frames, values):
    fc = curves.find(path, index=index)
    if fc is not None:
        curves.remove(fc)
    fc = curves.new(path, index=index)
    if group is not None:
        fc.group = group
    fc.keyframe_points.add(len(frames))
    flat = [x for f, v in zip(frames, values) for x in (f, v)]
    fc.keyframe_points.foreach_set("co", flat)
    for k in fc.keyframe_points:
        k.interpolation = "LINEAR"
    fc.update()


def _convert_action(action, turns, modes):
    """pose' = C^-1 pose C for every keyed bone, C = the bone's change of rest orientation."""
    for curves in _fcurves(action):
        for name, C in turns.items():
            base = 'pose.bones["%s"].' % bpy.utils.escape_identifier(name)
            found = {}
            for kind, size in (("location", 3), ("rotation_quaternion", 4), ("rotation_euler", 3), ("scale", 3)):
                got = [curves.find(base + kind, index=i) for i in range(size)]
                if any(got):
                    found[kind] = got
            if not found:
                continue
            frames = sorted({k.co.x for got in found.values() for fc in got if fc for k in fc.keyframe_points})
            group = next((fc.group for got in found.values() for fc in got if fc), None)

            def value(kind, f, default):
                return [fc.evaluate(f) if fc else d for fc, d in zip(found[kind], default)]
            Ci = C.inverted()
            Cm = C.to_matrix()
            if "location" in found:
                v = [Ci @ Vector(value("location", f, (0, 0, 0))) for f in frames]
                for i in range(3):
                    _write(curves, base + "location", i, group, frames, [x[i] for x in v])
            if "rotation_quaternion" in found or "rotation_euler" in found:
                quats, last = [], None
                for f in frames:
                    if modes.get(name, "QUATERNION") == "QUATERNION" and "rotation_quaternion" in found:
                        q = Quaternion(value("rotation_quaternion", f, (1, 0, 0, 0)))
                    else:
                        from mathutils import Euler
                        q = Euler(value("rotation_euler", f, (0, 0, 0)),
                                  modes.get(name, "XYZ")).to_quaternion()
                    q = Ci @ q.normalized() @ C
                    if last is not None:
                        q.make_compatible(last)
                    quats.append(q)
                    last = q
                for fc in found.get("rotation_euler", []):
                    if fc:
                        curves.remove(fc)
                for i in range(4):
                    _write(curves, base + "rotation_quaternion", i, group, frames, [q[i] for q in quats])
            if "scale" in found:
                v = []
                for f in frames:
                    s = value("scale", f, (1, 1, 1))
                    m = Cm.transposed() @ Matrix.Diagonal(s) @ Cm
                    v.append((m[0][0], m[1][1], m[2][2]))
                for i in range(3):
                    _write(curves, base + "scale", i, group, frames, [x[i] for x in v])


def connect_bones(context):
    scene = context.scene
    arms = [o for o in scene.objects if o.type == "ARMATURE" and not o.data.get(DONE)]
    if not arms:
        return 0
    if context.object and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    turns, modes = {}, {}
    for arm in arms:
        old = {b.name: b.matrix_local.to_quaternion() for b in arm.data.bones}
        pose = {p.name: (p.rotation_mode, p.matrix_basis.copy()) for p in arm.pose.bones}
        hidden = arm.hide_get()
        arm.hide_set(False)
        context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        _retail(arm)
        bpy.ops.object.mode_set(mode="OBJECT")
        arm.hide_set(hidden)
        arm.data[DONE] = True
        for b in arm.data.bones:
            C = old[b.name].inverted() @ b.matrix_local.to_quaternion()
            turns.setdefault(b.name, C)                   # the same skeleton gives the same turns
            mode, basis = pose[b.name]
            modes.setdefault(b.name, mode)
            p = arm.pose.bones[b.name]
            Cm = C.to_matrix().to_4x4()
            p.rotation_mode = "QUATERNION"
            p.matrix_basis = Cm.inverted() @ basis @ Cm
    done = 0
    for action in bpy.data.actions:
        if action.get(DONE):
            continue
        _convert_action(action, turns, modes)
        action[DONE] = True
        done += 1
    context.view_layer.update()
    print("vision_connect_bones: %d armature(s), %d action(s)" % (len(arms), done))
    return len(arms)


class OBJECT_OT_vision_connect_bones(bpy.types.Operator):
    bl_idname = "object.vision_connect_bones"
    bl_label = "Point Bones at Children"
    bl_description = "Move bone tails onto their children and convert the animation keys to match"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        n = connect_bones(context)
        self.report({"INFO"}, "%d armature(s) updated" % n if n else "nothing left to update")
        return {"FINISHED"}


if __name__ == "__main__":
    connect_bones(bpy.context)
