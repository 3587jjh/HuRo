#!/usr/bin/env python3
"""Cut your own copy of the Ego4D corpus to the segment boundaries of HuRo-Ego4D.

HuRo-Ego4D ships annotations only: no Ego4D pixel may be redistributed, so the segment video the
other HuRo subsets carry is absent there and has to be rebuilt from a corpus you downloaded
yourself. This writes it in the layout the pipeline reads, so stages 7 to 10 run on the result:

    tools/prepare_segments.py --tables HuRo-Ego4D/clips_chunked \
                              --source <your copy of the corpus>

writes `HuRo-Ego4D/clips_chunked/original/video/<clip_id>/<start>_<end>.mp4`, one file per segment
of the dataset, each the frames its table describes, and the
`HuRo-Ego4D/clips_chunked/original/video/<clip_id>.done` marker stage 7 requires beside it. The
output goes into the dataset's own tree because that is where the tables already are and stage 7
takes the two together; `--out` exists only to name that tree explicitly.

**Ego4D only.** EPIC-KITCHENS, Egocentric-10K and EgoVerse publish their `<start>_<end>.mp4`
segments on the Hub already — use those, and do not run this tool on them. Egocentric-10K
especially: its published frames were undistorted from the source's fisheye lens upstream of the
tables, which is why they carry `xi = 0`, so cutting its raw 1080p fisheye to the tables' size
would hand the pipeline frames whose geometry does not match its own annotations.

Two things make this more than `ffmpeg -ss`:

  * `start` and `end` index the clip **at the frame size and rate the tables record**, not the
    original file — the README's 256-pixel-shorter-side, 30 fps encode — so the target is read
    from the table rather than assumed. A clip that already matches is used as it is; anything
    else is re-encoded to that geometry for the run, and the re-encode is deleted as soon as the
    clip is done, so the corpus is never doubled on disk.
  * Stage 6 **rectifies** every frame before writing a segment, so the geometry columns in the
    dataset describe the rectified frame. Where `xi` is non-zero the same maps are rebuilt here
    from the table's own `fx, fy, cx, cy, xi` and applied. Rectification preserves the frame
    size, so a cut made without it is wrong in a way nothing downstream notices: the hand
    keypoints and camera poses simply do not line up with the pixels. Most Ego4D segments are
    affected.

Every segment written is checked against its table: frame count, frame size, and the pinhole the
rebuilt maps produce against the `pinhole_*` columns the dataset publishes. A segment that fails
is not written, the clip's marker is withheld, and the exit status is non-zero if any did.

    --check-only   run every table check, write nothing; needs neither the corpus nor ffmpeg
    --clips        comma list, or @file with one clip id per line (default: all in --tables)
    --jobs         clips in parallel (default 4; each uses one ffmpeg and one decoder)

ffmpeg is needed only to re-encode a clip that is not already at the tables' geometry.
"""
import argparse
import os
import os.path as osp
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.camera import need_undistort, build_undistort_maps, undistort_apply
from common.video import save_video_task

VIDEO_SUFFIXES = (".mp4", ".MP4", ".mov", ".MOV", ".mkv", ".MKV", ".avi", ".AVI", ".webm")
FPS = 30
# The subsets that publish their segment video; this tool is for the one that cannot.
SHIPS_VIDEO = {
    "HuRo-EPIC-KITCHENS": "EPIC-KITCHENS",
    "HuRo-Egocentric10K": "Egocentric-10K",
    "HuRo-EgoVerse": "EgoVerse",
}
WANTED = "HuRo-Ego4D"


def dataset_name(tables_root: Path):
    """The dataset's name from its card's title, or None when there is no card to read."""
    card = tables_root.parent / "README.md"
    if not card.is_file():
        return None
    for line in card.read_text(errors="replace").splitlines():
        m = re.match(r"#\s+(HuRo-\S+)\s*$", line)
        if m:
            return m.group(1)
    return None


def build_source_index(source_root: Path, clip_ids):
    """{clip_id: path} for the clips that have a source file.

    A clip id is the source file's name without its suffix (`common/paths.py:mp4_clip_id`), which
    holds for every HuRo corpus. The Ego4D CLI lays its downloads out as `<dir>/v2/clips/<uid>.mp4`,
    so pointing `--source` at that directory resolves every clip without a walk; a nested corpus is
    walked once, not once per clip."""
    index, missing = {}, []
    for clip_id in clip_ids:
        for suffix in VIDEO_SUFFIXES:
            direct = source_root / (clip_id + suffix)
            if direct.is_file():
                index[clip_id] = direct
                break
        else:
            missing.append(clip_id)
    if not missing:
        return index, []
    wanted, seen = set(missing), {}
    for dirpath, _, filenames in os.walk(source_root):
        for fn in filenames:
            stem, suffix = osp.splitext(fn)
            if suffix in VIDEO_SUFFIXES and stem in wanted:
                seen.setdefault(stem, []).append(Path(dirpath) / fn)
    duplicates = []
    for clip_id, hits in seen.items():
        if len(hits) > 1:
            shown = ", ".join(osp.relpath(h, source_root) for h in sorted(hits)[:4])
            duplicates.append(f"{clip_id}: {len(hits)} source files match, cannot choose: {shown}")
        else:
            index[clip_id] = hits[0]
    return index, duplicates


def probe(path: Path, clip_id: str = None):
    """(width, height, fps) of a video's first stream.

    Anything that is not a readable video is reported as that, named by its clip: the bare
    `tuple index out of range` a stream-less file used to raise said nothing about which file."""
    who = clip_id or Path(path).name
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                raise RuntimeError(f"{who}: {path} carries no video stream, so it cannot be the "
                                   "clip these tables index")
            st = c.streams.video[0]
            return st.codec_context.width, st.codec_context.height, float(st.average_rate or 0)
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"{who}: {path} could not be read as video "
                           f"({e.__class__.__name__}: {e})")


def source_at_table_geometry(src: Path, work: Path, W: int, H: int, clip_id: str):
    """The clip at the frame size and rate the dataset's indices refer to.

    The target comes from the table, not from a fixed recipe. A clip that already matches is used
    as it is; anything else is re-encoded to exactly W x H into `work`, which the caller removes
    when the clip is done. Nothing re-encoded is kept between runs: a kept file was read again
    whatever had happened to the source beside it, so a clip re-downloaded after arriving
    truncated was cut from the truncated copy. The command below is the one the published
    segments were made
    with. The shorter side is set by expression and the longer one follows the source's aspect
    ratio, so the scaler sees the same geometry it saw then; the result is checked against the
    table's W x H either way. An `fps` filter is added only for a source that is not already at
    30 fps, because inserting one changes the pixels of a source that is."""
    sw, sh, sfps = probe(src, clip_id)
    if (sw, sh) == (W, H) and abs(sfps - FPS) < 0.01:
        return src
    if abs((sw / sh) - (W / H)) > 0.02:
        raise RuntimeError(f"{clip_id}: the source is {sw}x{sh} and the tables describe {W}x{H}, "
                           "a different aspect ratio. Re-encoding would distort the frame, so "
                           "this is almost certainly the wrong source file.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"{clip_id}: the source is {sw}x{sh} at {sfps:.3f} fps and the tables describe "
            f"{W}x{H} at {FPS} fps, so it has to be re-encoded first, and ffmpeg is not on "
            "PATH. setup/setup.sh installs it. A corpus already at the tables' geometry needs "
            "no ffmpeg at all.")
    work.parent.mkdir(parents=True, exist_ok=True)
    tmp = work.with_suffix(".tmp.mp4")
    short = min(W, H)
    scale = (f"scale=w=if(gte(iw\\,ih)\\,-2\\,trunc(({short})/2)*2)"
             f":h=if(gte(iw\\,ih)\\,trunc(({short})/2)*2\\,-2)")
    vf = scale if abs(sfps - FPS) < 0.01 else f"fps={FPS},{scale}"
    cmd = ["ffmpeg", "-nostdin", "-y", "-i", str(src), "-map", "0:v:0",
           "-vf", f"{vf},setsar=1", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-threads", "1", "-an", str(tmp)]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed on {src.name}:\n{r.stderr.decode()[-2000:]}")
    got = probe(tmp, clip_id)[:2]
    if got != (W, H):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{clip_id}: the re-encode came out {got[0]}x{got[1]} and the tables "
                           f"describe {W}x{H}. The source's aspect ratio does not reduce to the "
                           "published one, so this is not the clip these tables index.")
    os.replace(tmp, work)
    return work


def segment_table(annot_dir: Path, stem: str):
    """(row count, row 0) of a segment's table — everything this tool needs from it."""
    t = pq.read_table(annot_dir / f"{stem}.parquet")
    cols = ["height", "width", "fx", "fy", "cx", "cy", "xi",
            "pinhole_fx", "pinhole_fy", "pinhole_cx", "pinhole_cy"]
    head = {c: t.column(c)[0].as_py() for c in cols if c in t.schema.names}
    return t.num_rows, head


def clip_maps(head, clip_id):
    """(needs_undistort, map1, map2) for a clip, with the rebuilt pinhole checked against the
    `pinhole_*` columns. A mismatch means the maps are not stage 6's, so the cut would be wrong."""
    shape = (int(head["height"]), int(head["width"]))
    intr = [head["fx"], head["fy"], head["cx"], head["cy"], head["xi"]]
    nd = need_undistort(intr, shape)
    if nd is None:
        raise RuntimeError(f"{clip_id}: the table's intrinsics are not a usable camera model")
    if not nd:
        return False, None, None
    map1, map2, _, intr_new = build_undistort_maps(shape, intr, auto=True)
    want = [head.get("pinhole_fx"), head.get("pinhole_fy"),
            head.get("pinhole_cx"), head.get("pinhole_cy")]
    if all(w is not None for w in want):
        got = [float(x) for x in intr_new[:4]]
        if not np.allclose(got, [float(w) for w in want], rtol=1e-4, atol=1e-3):
            raise RuntimeError(
                f"{clip_id}: the rebuilt pinhole {['%.4f' % g for g in got]} does not match the "
                f"published {['%.4f' % float(w) for w in want]}. The rectification this tool "
                "applies is not the one the annotations were made against.")
    return True, map1, map2


def mark_done(path: Path):
    """Stage 6's marker, written the way stage 6 writes it."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb"):
        pass
    os.replace(tmp, path)


def do_clip(tables_root, src_path, out_root, clip_id, check_only):
    """Re-encode one clip and cut every segment the dataset lists for it. Returns a report."""
    annot_dir = Path(tables_root) / "original" / "annot" / clip_id
    stems = sorted(p.stem for p in annot_dir.glob("*.parquet"))
    rep = {"clip": clip_id, "segments": len(stems), "written": 0, "skipped": 0,
           "missing_source": 0, "rectified": False, "reencoded": 0, "marked": False, "errors": []}
    if not stems:
        rep["errors"].append(f"{clip_id}: no segment tables under {annot_dir}")
        return rep

    out_video = Path(out_root + "_chunked") / "original" / "video" / clip_id
    want, on_disk = {}, []                      # stem -> (start, end, rows, head)
    for stem in stems:
        start, end = (int(x) for x in stem.split("_"))
        rows, head = segment_table(annot_dir, stem)
        if end - start + 1 != rows:
            rep["errors"].append(f"{clip_id}/{stem}: the table has {rows} rows but the name spans "
                                 f"{end - start + 1} frames (start and end are inclusive)")
            continue
        if not check_only and (out_video / f"{stem}.mp4").is_file():
            rep["skipped"] += 1
            on_disk.append(stem)
            continue
        want[stem] = (start, end, rows, head)

    # The table checks and the rectification cross-check come first: they need no source video,
    # and they are what --check-only exists for.
    head0 = (next(iter(want.values()))[3] if want
             else segment_table(annot_dir, on_disk[0])[1] if on_disk else None)
    if head0 is not None:
        try:
            undist, map1, map2 = clip_maps(head0, clip_id)
        except Exception as e:
            rep["errors"].append(str(e))
            return rep
        rep["rectified"] = bool(undist)
    if not want:
        _mark_if_complete(out_video, clip_id, stems, rep, check_only)
        return rep

    if src_path is None:
        rep["missing_source"] = 1
        # In --check-only the corpus is not the subject: every table check above has run, and a
        # clip you have not downloaded yet is not a failure of this dataset.
        if not check_only:
            rep["errors"].append(f"{clip_id}: no source video found")
        return rep
    if check_only:
        rep["written"] = len(want)
        return rep

    H, W = int(head0["height"]), int(head0["width"])
    # The re-encode is this run's own working file, not a cache. A cached one was reused whatever
    # had happened to the source beside it, so a reader who re-downloaded a clip that had arrived
    # truncated got the truncated re-encode again, and an error naming a frame count that no
    # longer matched anything on disk. It is removed as soon as the clip is done, which also keeps
    # the corpus from being doubled on disk. Nothing is lost by that: a finished clip returns above
    # without reaching here, so a kept file could only ever have been read on a retry of a clip
    # that failed — exactly the case where it was wrong.
    work = Path(out_root + "_source30") / f"{clip_id}.{os.getpid()}.mp4"
    try:
        enc = source_at_table_geometry(Path(src_path), work, W, H, clip_id)
    except Exception as e:
        rep["errors"].append(str(e))
        work.unlink(missing_ok=True)
        return rep
    try:
        rep["reencoded"] = int(enc != Path(src_path))
        out_video.mkdir(parents=True, exist_ok=True)
        # One decode pass. Segments may overlap, so every segment covering the current frame keeps a
        # copy; a segment is encoded and dropped as soon as its last frame goes by, which bounds
        # memory by the longest overlap rather than by the clip.
        active, pending = [], sorted(want.items(), key=lambda kv: kv[1][0])
        idx = -1
        try:
            with av.open(str(enc)) as container:
                for idx, frame in enumerate(container.decode(video=0)):
                    while pending and pending[0][1][0] == idx:
                        stem, (s, e, rows, _) = pending.pop(0)
                        active.append({"stem": stem, "end": e, "rows": rows, "frames": []})
                    if not active and not pending:
                        break
                    if not active:
                        continue
                    im = frame.to_ndarray(format="bgr24")
                    if (im.shape[0], im.shape[1]) != (H, W):
                        raise RuntimeError(
                            f"{clip_id}: decoded {im.shape[1]}x{im.shape[0]} but the tables "
                            f"describe {W}x{H}. This is not the file these tables index.")
                    if undist:
                        im = undistort_apply(im, map1, map2)
                    for buf in active:
                        buf["frames"].append(im)
                    for buf in [b for b in active if b["end"] == idx]:
                        active.remove(buf)
                        _write(out_video, buf, W, H, clip_id, rep)
        except Exception as e:
            rep["errors"].append(f"{clip_id}: {e}")
            return rep
        # A source shorter than the dataset's own copy leaves segments behind: those that were
        # opened and never closed, and those whose first frame the decode never reached. Both are
        # failures — without this the tool reported a short clip as a clean run.
        last = (f"the re-encode ends at frame {idx}" if idx >= 0
                else "the re-encode decoded no frames")
        for buf in active:
            rep["errors"].append(f"{clip_id}/{buf['stem']}: {last}, before the segment's last "
                                 f"frame {buf['end']}")
        for stem, (s, e, _rows, _head) in pending:
            rep["errors"].append(f"{clip_id}/{stem}: {last}, before the segment's first frame {s}")
        _mark_if_complete(out_video, clip_id, stems, rep, check_only)
        return rep
    finally:
        if enc != Path(src_path):
            work.unlink(missing_ok=True)


def _mark_if_complete(out_video: Path, clip_id, stems, rep, check_only):
    """Stage 7 refuses a clip whose annotations are there without this marker beside its video, so
    it is written once every segment of the clip is on disk — newly cut or already there — and
    withheld the moment one is missing."""
    if check_only or rep["errors"]:
        return
    if not all((out_video / f"{stem}.mp4").is_file() for stem in stems):
        return
    marker = out_video.parent / f"{clip_id}.done"
    if not marker.exists():
        mark_done(marker)
    rep["marked"] = True


def _write(out_video, buf, W, H, clip_id, rep):
    if len(buf["frames"]) != buf["rows"]:
        rep["errors"].append(f"{clip_id}/{buf['stem']}: cut {len(buf['frames'])} frames, the "
                             f"table has {buf['rows']} rows")
        return
    save_video_task(str(out_video / f"{buf['stem']}.mp4"), buf["frames"], FPS, (W, H))
    rep["written"] += 1
    buf["frames"].clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True,
                    help="HuRo-Ego4D's clips_chunked directory, as downloaded")
    ap.add_argument("--source", default=None,
                    help="your own copy of the Ego4D corpus (the Ego4D CLI's <dir>/v2/clips). "
                         "Required unless --check-only, which reads no video at all")
    ap.add_argument("--out", default=None,
                    help="the tree to write into, without the _chunked suffix, as the stages take "
                         "it. Defaults to --tables with that suffix removed, which is the only "
                         "value stage 7 can use: it lists clips from <out>_chunked/original/annot")
    ap.add_argument("--clips", default=None, help="comma list, or @file with one clip id per line")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--check-only", action="store_true",
                    help="run every table check, write nothing; needs neither the corpus nor "
                         "ffmpeg, and clips you have not downloaded are reported, not failed")
    args = ap.parse_args()
    if args.source is None and not args.check_only:
        ap.error("--source is required unless --check-only, which reads no video at all")

    tables_root = Path(osp.normpath(args.tables))
    annot_root = tables_root / "original" / "annot"
    if not annot_root.is_dir():
        sys.exit(f"{annot_root} does not exist — is --tables the dataset's clips_chunked?")
    if not tables_root.name.endswith("_chunked"):
        sys.exit(f"--tables {tables_root} does not end in _chunked, so the tree to write into "
                 "cannot be derived from it. Point it at the dataset's clips_chunked directory.")

    # The three subsets that publish their segment video must not be re-cut: for Egocentric-10K
    # the result would be geometrically wrong, and for the other two it would merely replace
    # files the Hub already carries.
    name = dataset_name(tables_root)
    if name in SHIPS_VIDEO:
        sys.exit(f"{tables_root.parent.name} is the {SHIPS_VIDEO[name]} subset, which publishes "
                 "its <start>_<end>.mp4 segments on the Hub — use those. This tool is for "
                 "HuRo-Ego4D, the one subset whose source pixels cannot be redistributed."
                 + ("\nEgocentric-10K's published frames were undistorted from the source's "
                    "fisheye lens before the tables were made, which is why they carry xi = 0, so "
                    "a cut from the raw source would not match its own annotations."
                    if name == "HuRo-Egocentric10K" else ""))
    if name is None:
        print(f"note: no dataset card beside {tables_root.name}, so the subset could not be "
              f"confirmed. This tool is for {WANTED} only.")
    elif name != WANTED:
        print(f"note: the card beside {tables_root.name} reads {name}, not {WANTED}. This tool is "
              f"for {WANTED} only.")

    # The output has to land in the tables' own tree: stage 7 lists clips from
    # <input_dir>_chunked/original/annot, so video written anywhere else leaves it with nothing to
    # do and it exits cleanly having done nothing.
    out_root = str(tables_root)[: -len("_chunked")]
    # Compared as real paths, so the same tree named absolutely, or through a link or a `..`, is
    # the same tree and not a refusal.
    if args.out is not None and osp.realpath(args.out) != osp.realpath(out_root):
        sys.exit(f"--out {args.out} names a different tree from the one your tables are in, and "
                 f"stage 7 reads the two together: it would list clips from "
                 f"{osp.normpath(args.out)}_chunked/original/annot, find none, and exit having "
                 f"written nothing. Drop --out, or pass --out {out_root}.")

    # An earlier version kept every re-encode here, which is about as large again as the corpus
    # itself, and a killed run can leave one behind. Nothing reads them, so say so rather than
    # leave the reader to find the directory.
    stale = sorted(Path(out_root + "_source30").glob("*.mp4")) if not args.check_only else []
    if stale:
        mib = sum(f.stat().st_size for f in stale) / 2**20
        size = f"{mib / 1024:.1f} GiB" if mib >= 1024 else f"{mib:.0f} MiB"
        print(f"note: {len(stale)} re-encoded clip{'' if len(stale) == 1 else 's'} ({size}) "
              f"{'is' if len(stale) == 1 else 'are'} left in {out_root}_source30 from an earlier "
              "run. Nothing reads that directory; it can be deleted.")

    if args.clips is None:
        clips = sorted(p.name for p in annot_root.iterdir() if p.is_dir())
    elif args.clips.startswith("@"):
        clips = [ln.strip() for ln in open(args.clips[1:]) if ln.strip()]
    else:
        clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    if not clips:
        sys.exit("no clips selected")

    index, duplicates = (build_source_index(Path(args.source), clips) if args.source
                         else ({}, []))
    for d in duplicates:
        print("  !", d)
    ambiguous = {d.split(":", 1)[0] for d in duplicates}
    clips = [c for c in clips if c not in ambiguous]
    if not clips:
        sys.exit(f"every selected clip has more than one matching source file under {args.source}")
    print(f"{len(clips)} clips, {args.jobs} at a time"
          + (" — checking only, nothing is written" if args.check_only else "")
          + (f"; {len(index)} of them found under {args.source}" if args.source
             else "; no --source given, so the tables are all that is checked"))
    totals = {"segments": 0, "written": 0, "skipped": 0, "missing_source": 0, "reencoded": 0}
    errors, rectified, marked = list(duplicates), 0, 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(do_clip, str(tables_root), str(index[c]) if c in index else None,
                          out_root, c, args.check_only): c for c in clips}
        for n, fut in enumerate(as_completed(futs), 1):
            rep = fut.result()
            for k in totals:
                totals[k] += rep[k]
            rectified += int(rep["rectified"])
            marked += int(rep["marked"])
            errors += rep["errors"]
            for e in rep["errors"]:
                print("  !", e)
            print(f"[{n}/{len(clips)}] {rep['clip']}: {rep['written']} of {rep['segments']}"
                  + (f", {rep['skipped']} already there" if rep["skipped"] else ""))

    verb = "would write" if args.check_only else "wrote"
    print(f"\n{verb} {totals['written']} segments of {totals['segments']}, "
          f"{totals['skipped']} already present, {len(errors)} failed")
    print(f"{rectified} of {len(clips)} clips need rectification; their geometry columns "
          "describe the rectified frame")
    if totals["missing_source"]:
        where = f" under {args.source}" if args.source else ""
        print(f"{totals['missing_source']} clips have no source video{where}"
              + (" — every table check above still ran on them" if args.check_only
                 else "; download them and run this again"))
    if not args.check_only:
        # Every re-encode this run made is already gone; the directory itself goes with it.
        try:
            os.rmdir(out_root + "_source30")
        except OSError:
            pass
        print(f"{marked} of {len(clips)} clips are complete and carry their "
              "original/video/<clip_id>.done marker")
        if totals["written"] or totals["skipped"]:
            print(f"segments are under {out_root}_chunked/original/video/")
        if marked == len(clips):
            print(f"point the stages at --input_dir {out_root}")
        else:
            print(f"{len(clips) - marked} of {len(clips)} clips are not complete. Stage 7 raises "
                  "on a clip whose annotations are present without its marker, so finish or "
                  "remove those before running it.")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
