"""Join the released LGD object-ID splits to the original RGB and part annotations."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

from PIL import Image

from .prepare_data import JoinedReader, TextUnpickler, instruction, rectangles

LABELS = ("train_seen", "test_seen", "test_unseen")
COMMIT = "501904dc5c30c8fad58d90f7e4f49b4095f11eb0"
BLOBS = dict(zip(LABELS, ("fb73692df8d005d1c1bb6c9265e0c45756f83cc3",
                          "10309a5e2260233ac4a14274144262844458b861",
                          "80cbf9835fde4c739bf23b2b64e798f90bac8db9")))


def read_official(source):
    split = {}
    for name in LABELS:
        data = (source / (name + ".obj")).read_bytes()
        digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if digest != BLOBS[name]:
            raise ValueError(f"Official blob mismatch: {name}")
        keys = TextUnpickler(io.BytesIO(data)).load()
        if len(keys) != len(set(keys)) or not all(re.fullmatch(r"[a-f0-9]{64}_\d+", k) for k in keys):
            raise ValueError(f"Invalid or duplicate official IDs: {name}")
        split[name] = set(keys)
    for a, b in itertools.combinations(LABELS, 2):
        if split[a] & split[b]:
            raise ValueError(f"Overlapping official object IDs: {a}, {b}")
    return split


def read_annotations(raw, name, ext, membership, decode):
    result = {}
    count = 0
    with ZipFile(raw/(name+".zip")) as archive:
        for entry in archive.infolist():
            path = entry.filename
            if not path.startswith(name+"/") or not path.endswith(ext):
                continue
            count += 1
            key = path[len(name)+1:-len(ext)]
            if key.rpartition("_")[0] in membership:
                if key in result:
                    raise ValueError(f"Duplicate archive member {path}")
                result[key] = decode(archive.read(entry))
    print(name, "matched", len(result), "of", count, flush=True)
    return result, count


def prepare(raw, sources, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    splits = read_official(sources)
    membership = {oid:name for name, ids in splits.items() for oid in ids}
    scenes = {name:{k.partition("_")[0] for k in ids} for name, ids in splits.items()}
    needed = set.union(*scenes.values())
    audit = {"source_repository":"Fsoft-AIC/LGD","source_commit":COMMIT, "source_git_blob_sha1":BLOBS,
             "archive_revisions":json.loads((raw/"manifest.json").read_text()), "splits":{},
             "scene_intersections":{a+"__"+b:sorted(scenes[a]&scenes[b]) for a,b in itertools.combinations(LABELS,2)}}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"data"
        images=stage/"images"
        images.mkdir(parents=True)
        sizes={}
        with ExitStack() as stack:
            files=[stack.enter_context((raw/name).open("rb")) for name in ("image_part_aa","image_part_ab")]
            arc=stack.enter_context(ZipFile(JoinedReader(files)))
            chosen=[entry for entry in arc.infolist() if entry.filename.startswith("image/")
                    and entry.filename.endswith(".jpg") and entry.filename[6:-4] in needed]
            for entry in sorted(chosen,key=lambda e:e.header_offset):
                scene=entry.filename[6:-4]
                if scene in sizes: raise ValueError(f"Duplicate image {scene}")
                contents=arc.read(entry)
                with Image.open(io.BytesIO(contents)) as image:
                    image.load()
                    sizes[scene]=image.size
                (images/(scene+".jpg")).write_bytes(contents)
        del arc, chosen
        print("RGB matched", len(sizes), "of",len(needed),flush=True)
        prompts,n_prompts=read_annotations(raw,"grasp_instructions",".pkl",membership,instruction)
        boxes,n_boxes=read_annotations(raw,"grasp_label_positive",".pt",membership,rectangles)
        audit["total_archive_instructions"]=n_prompts
        audit["total_archive_positive_files"]=n_boxes
        audit["official_matched_instruction_files"]=len(prompts)
        audit["missing_images"]=sorted(needed-sizes.keys())
        if prompts.keys()!=boxes.keys():
            raise ValueError("Mismatched instruction / positive-label keys within official object IDs")
        counts={name:Counter() for name in LABELS}
        covered={name:set() for name in LABELS}
        with ExitStack() as stack:
            streams={name:stack.enter_context((stage/(name+".jsonl")).open("w")) for name in LABELS}
            skipped=stack.enter_context((stage/"excluded_parts.jsonl").open("w"))
            for key in sorted(prompts):
                scene,obj,part=key.rsplit("_",2)
                oid=scene+"_"+obj
                name=membership[oid]
                if scene not in sizes:
                    reason="missing_image"
                else:
                    w,h=sizes[scene]
                    valid=[b for b in boxes[key] if 0<=b[0]<w and 0<=b[1]<h]
                    reason="" if valid else "no_in_frame_positive_center"
                if reason:
                    counts[name][reason]+=1
                    print(json.dumps({"key":key,"split":name,"reason":reason}),file=skipped)
                    continue
                covered[name].add(oid)
                counts[name]["samples"]+=1
                row=dict(key=key,scene=scene,object_id=int(obj),part_id=int(part),image="images/"+scene+".jpg",
                         prompt=prompts[key],boxes=valid)
                print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=streams[name])
        for name in LABELS:
            counts[name]["official_objects"]=len(splits[name])
            counts[name]["official_scenes"]=len(scenes[name])
            counts[name]["matched_objects"]=len(covered[name])
            counts[name]["usable_scenes"]=len({k.partition("_")[0] for k in covered[name]})
            audit["splits"][name]={**counts[name],"missing_object_ids":sorted(splits[name]-covered[name]),
                    "manifest_sha256":hashlib.sha256((stage/(name+".jsonl")).read_bytes()).hexdigest()}
            if not counts[name]["samples"]: raise RuntimeError(f"Empty split: {name}")
        usable={name:{key.partition("_")[0] for key in covered[name]} for name in LABELS}
        audit["usable_scene_intersections"]={a+"__"+b:sorted(usable[a]&usable[b]) for a,b in itertools.combinations(LABELS,2)}
        (stage/"split_audit.json").write_text(json.dumps(audit,indent=2))
        stage.rename(out)
    print({k:dict(v) for k,v in counts.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",type=Path,default=Path("datasets/Grasp-Anything-pp"))
    p.add_argument("--sources",type=Path,default=Path("datasets/lgd_split_sources_501904d"))
    p.add_argument("--out",type=Path,default=Path("datasets/grasp_pp_lgd_501904d"))
    a=p.parse_args()
    prepare(a.archives,a.sources,a.out)
