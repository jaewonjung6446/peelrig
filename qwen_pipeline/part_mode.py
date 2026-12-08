r"""Part motion mode: should each cut part move as one solid chunk (rigid) or as a bending mesh (bend)?

The stretchy mesh rig lets every part bend, and the animation model did not know which parts are hard. So a stone arm, a shell
or a bottle could end up curving like rubber, while a tail or a feather got a stiff one-bone swing. Before the animation step
Claude looks at the source, the parts sheet and every part image and labels each part:

  rigid  shells, armour, stone, metal, wood, glass, weapons and held props, horns, claws, hard leg segments, eyes / decals.
         Animated by whole-part rotation / translation around the joint; joints are hidden by overlap like a cut-out rig.
  bend   flesh, cloth, hair, feathers, tails, tentacles, stems, liquids, squishy bodies. Animated with chain bones that follow one
         after another (follow-through), or squash / stretch for compact blobs.

Result: <run>/rig/part_mode.json {"parts": {name: {"mode", "why", "pivot" | "bend_axis", "segments"}}, "note", "sig"} (cached
by the part images). qwen_rig.anim() adds the list to the animation request and to anim_plan.json (the plan you approve).

  python qwen_pipeline/part_mode.py <run or run/rig> [--force]
  python qwen_pipeline/part_mode.py --table <run> [<run> ...]      markdown table

Switches: QWEN_PART_MODE=0 turns it off. QWEN_PART_MODE_MESH=1 (default off) also gives rigid parts one-bone mesh weights
("rigid": true in rig_project.json; neighbours still follow their bone). Model: PART_MODE_MODEL (default settings.CLAUDE_MODEL).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

PIPE = Path(__file__).resolve().parent
ROOT = PIPE.parent / "rigkit"
VER = 2


def _model():
    if os.environ.get("PART_MODE_MODEL"):
        return os.environ["PART_MODE_MODEL"]
    sys.path.insert(0, str(ROOT))
    import settings
    return settings.CLAUDE_MODEL


PROMPT = """You are a senior Spine 2D animator deciding, for EACH cut part of one character, how it should move:
  "rigid" = moves as one solid chunk: the whole image only rotates/translates around its pivot (no mesh bending). Gaps at joints are
            hidden by overlap (one part covering the other), exactly like a hand-made cut-out rig.
  "bend"  = the image is a deforming mesh: it curves along its length with 2-4 chain bones that follow one after another (follow-through),
            or squashes/stretches like jelly.

Look at the pictures with the Read tool first:
  - source art: {src}
  - cut parts sheet (each part on grey with its name): {sheet}
  - single part images: {files}

Character: {creature}
Parts (name | bone | box x,y,w,h in source px | length/width ratio | chain bones already on this part):
{parts}

Judge every part by these criteria, in this order:
1. MATERIAL. Hard things are rigid: shells, carapaces, armour, plates, helmets, crowns, metal/glass/ceramic/wood/stone (bottle, cloche lid,
   plate, bone handle, cork, rock, golem stone body), weapons/tools/held props, horns, beaks, claws/pincers, hard insect leg segments,
   heads made of shell/stone/metal/wood, eyes/badges (decals). A HEAD IS NOT AUTOMATICALLY HARD: judge the material you actually see.
   A head made of soft food or flesh (banana flesh, radish, dough, jelly, mushroom cap, meat) is "bend" with bend_axis "squash",
   segments 1, even if it has a face, teeth or small horns drawn on it — a gentle squash keeps the face readable. Soft things bend: peel, flesh, slime, sauce/liquid streams, cloth/scarves/bandanas/ruffs/skirts,
   hair, feathers, fur tufts, tails, tentacles, antennae, plant stems/leaves/seaweed/moss, mushroom stalks, fat squishy bodies.
2. SHAPE. A long thin part (length >= ~2.5x width) that is soft should bend along its long axis; a compact soft blob should squash
   (bend with segments 1). A long part that is hard stays rigid even if long (a sword, a staff, a crab leg segment).
3. JOINT POSITION. If the part's motion is really a rotation around one end where it attaches (an arm swinging at the shoulder,
   a lid hinging, a pincer opening), and the material is hard -> rigid. If the part must curve between its root and tip
   (a tail swishing, a stalk swaying, a peel flap flopping) -> bend.
4. OVERLAP COVER. If this part sits on top of / under another part so the joint is covered when it rotates, rigid is safe.
   If the part is a thin skin that has to stay glued to the neighbour with no covering overlap (e.g. a body seam), prefer bend so it stretches
   instead of opening a gap.
A character can be mostly rigid (a robot/golem) or mostly bendy (a banana, a jelly). Do not force a mix. Eyes, mouths and small decals
on the face are "rigid" (they ride on the head). Keep the decision about the PART's own material, not the whole creature's.

For bend parts also give:
  "bend_axis": "along" (curves along its long axis, tail/stalk/feather) or "squash" (whole blob squashes/stretches),
  "segments": how many bone links you'd use along it (1 = squash only, 2-4 for long strands).
For rigid parts give "pivot": where it rotates from, in a few words (e.g. "lower end, where it meets the body").

Answer with ONE ```json block, every part listed exactly once, "why" in one short line (mention the material/shape reason):
{{"parts": {{"<part>": {{"mode": "rigid", "why": "...", "pivot": "..."}},
            "<part2>": {{"mode": "bend", "why": "...", "bend_axis": "along", "segments": 3}}}},
  "note": "one short summary"}}
"""


def jread(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return default


def jwrite(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def on():
    return os.environ.get("QWEN_PART_MODE", "1").strip().lower() not in ("0", "false", "off", "no")


def mesh_on():
    return on() and os.environ.get("QWEN_PART_MODE_MESH", "0").strip().lower() in ("1", "true", "on", "yes")


def rig_dir(p):
    p = Path(p)
    return p / "rig" if (p / "rig" / "rig_project.json").exists() or (p / "rig" / "layout.json").exists() else p


def _parts(out):
    """[(name, bone, x, y, w, h, chain_links)] from rig_project.json, else layout.json."""
    S = jread(out / "rig_project.json")
    res = []
    if S:
        B = S.get("bones") or {}
        for p in S["parts"]:
            if p.get("kind") == "shadow" or p["name"].startswith("shadow"):
                continue
            links = [n for n, b in B.items() if b.get("chain") == p["name"]]
            res.append((p["name"], p.get("bone", p["name"]), p.get("x", 0), p.get("y", 0), p.get("w", 0), p.get("h", 0), links))
        return res
    for m in jread(out / "layout.json", []) or []:
        if m.get("kind") == "shadow":
            continue
        res.append((m["name"], m["name"], m["x"], m["y"], m["w"], m["h"], []))
    return res


def _ratio(out, name, w, h):
    """length / width of the part's alpha shape (principal axes)."""
    try:
        import numpy as np
        from PIL import Image
        a = np.array(Image.open(out / "parts" / f"{name}.png").convert("RGBA"))[..., 3] > 128
        ys, xs = np.nonzero(a)
        if len(xs) < 20:
            return round(max(w, h) / max(1, min(w, h)), 1)
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float))))
        return round(float(np.sqrt(ev[1] / max(ev[0], 1e-6))), 1)
    except Exception:
        return round(max(w, h) / max(1, min(w, h)), 1)


def _sig(out, parts):
    h = hashlib.md5(f"v{VER}".encode())
    for n, *_ in parts:
        f = out / "parts" / f"{n}.png"
        h.update(n.encode())
        if f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()


def analyze(run, force=False, log=print):
    out = rig_dir(run)
    parts = _parts(out)
    if not parts:
        raise SystemExit(f"no parts: {out}")
    sig = _sig(out, parts)
    pf = out / "part_mode.json"
    old = jread(pf)
    if old and old.get("sig") == sig and not force:
        return old
    R = out.parent if out.name == "rig" else out
    rd = jread(R / "read.json", {}) or jread(out / "read.json", {}) or {}
    sheet = out / "parts_sheet.png" if (out / "parts_sheet.png").exists() else R / "parts_assembled.jpg"
    lines = [f"- {n} | {b} | {x},{y},{w},{h} | {_ratio(out, n, w, h)} | {', '.join(links) or '-'}"
             for n, b, x, y, w, h, links in parts]
    pr = PROMPT.format(src=(out / "source.png").resolve(), sheet=sheet.resolve(),
                       files=", ".join(str((out / "parts" / f"{n}.png").resolve()) for n, *_ in parts),
                       creature=rd.get("creature", "") or rd.get("creature_ko", ""), parts="\n".join(lines))
    sys.path.insert(0, str(ROOT))
    import spine_auto
    model = _model()
    ans = spine_auto.ask(pr, model, out, "part_mode")
    got = ans.get("parts") or {}
    res = {}
    for n, *_ in parts:
        q = got.get(n) or {}
        mode = q.get("mode") if q.get("mode") in ("rigid", "bend") else "bend"   # missing -> bend (same as before)
        e = {"mode": mode, "why": str(q.get("why", "(no answer)"))[:120]}
        if mode == "bend":
            e["bend_axis"] = q.get("bend_axis") if q.get("bend_axis") in ("along", "squash") else "along"
            try:
                e["segments"] = max(1, min(4, int(q.get("segments", 2))))
            except Exception:
                e["segments"] = 2
        else:
            e["pivot"] = str(q.get("pivot", ""))[:40]
        res[n] = e
    rec = {"sig": sig, "ver": VER, "model": model, "parts": res, "note": ans.get("note", "")}
    jwrite(pf, rec)
    log(f"part modes: rigid {[n for n, e in res.items() if e['mode'] == 'rigid']} / bend {[n for n, e in res.items() if e['mode'] == 'bend']}")
    return rec


def load(out):
    if not on():
        return None
    rec = jread(Path(out) / "part_mode.json")
    return rec if rec and rec.get("parts") else None


def plan_list(out):
    """list for anim_plan.json (the plan you approve)."""
    rec = load(out)
    if not rec:
        return None
    return [{"part": n, "mode": "rotate as one piece" if e["mode"] == "rigid" else "bend the mesh", "why": e.get("why", "")}
            for n, e in rec["parts"].items()]


def anim_hint(out, S=None):
    """text appended to the animation request."""
    rec = load(out)
    if not rec:
        return ""
    B = (S or {}).get("bones") or {}
    rig_, bend = [], []
    for n, e in rec["parts"].items():
        links = [b for b, v in B.items() if v.get("chain") == n and not v.get("limb")]
        if e["mode"] == "rigid":
            rig_.append(n + (f" (keep its chain links {', '.join(links)} at 0, key only the root bone)" if links else ""))
        else:
            how = "the whole blob squashes / stretches" if e.get("bend_axis") == "squash" else f"bends along its length in {e.get('segments', 2)} links"
            bend.append(f"{n} ({how}" + (f", chain {n} -> {' -> '.join(links)}" if links else "") + ")")
    t = "\n\n[Part motion modes - from the image analysis, follow them]\n"
    if rig_:
        t += ("- Hard parts (rigid): " + "; ".join(rig_) + "\n  -> rotate / move each as one piece only. Never bend them (no different "
              "angles on their chain links). Hide joints by overlap; rotate around the attached end instead of moving far from the body.\n")
    if bend:
        t += ("- Soft parts (bend): " + "; ".join(bend) + "\n  -> bend the mesh. The root bone moves first and each next link follows "
              "0.05-0.1 s later (follow-through), so the tip moves last and most. A blob without links squashes / stretches with "
              "sx / sy (keep the volume).\n")
    return t


def mark_mesh(out, S, log=print):
    """QWEN_PART_MODE_MESH=1: rigid parts get "rigid": true -> their own vertices follow only their bone (rig_template meshW and
    mesh_skin.weights_stretch). Unlike "prop" they stay in the gap measurement and seam fill, and neighbours still follow them.
    Returns True when a flag changed."""
    rec = load(out)
    want = set()
    if rec and mesh_on():
        sys.path.insert(0, str(ROOT))
        import mesh_skin
        want = {n for n, e in rec["parts"].items() if e["mode"] == "rigid" and not mesh_skin.is_face(n)}
    changed = False
    for p in S["parts"]:
        if p["name"] in want and not p.get("rigid"):
            p["rigid"] = True
            changed = True
        elif p.get("rigid") and p["name"] not in want:
            p.pop("rigid", None)
            changed = True
    if changed:
        log(f"part modes mesh: rigid one-bone {sorted(want)}")
    return changed


def table(runs):
    rows = ["| run | rigid (rotate) | bend (mesh) | note |", "|---|---|---|---|"]
    for r in runs:
        rec = jread(rig_dir(r) / "part_mode.json")
        if not rec:
            rows.append(f"| {Path(r).name} | (none) | | |")
            continue
        P = rec["parts"]
        rg = [n for n, e in P.items() if e["mode"] == "rigid"]
        bd = [f"{n}({e.get('segments', '')}{' squash' if e.get('bend_axis') == 'squash' else ''})" for n, e in P.items() if e["mode"] == "bend"]
        rows.append(f"| {Path(r).name} | {', '.join(rg) or '-'} | {', '.join(bd) or '-'} | {rec.get('note', '')} |")
    return "\n".join(rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "--table":
        print(table(a[1:]))
    else:
        rec = analyze(a[0], force="--force" in a)
        for n, e in rec["parts"].items():
            print(f"{n:28s} {e['mode']:6s} {e.get('segments', '')!s:2s} {e['why']}")
        print("note:", rec.get("note", ""))
