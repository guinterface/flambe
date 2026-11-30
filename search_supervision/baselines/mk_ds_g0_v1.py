"""Generator: run/lead_ds_g0_anycard_v1.sh from run/lead_ny_pose_frames_anycard_v1.sh c6d6e03e (not changed). DS G0 (bar l7; DS_PORT_PLAN.md): one GPU job renders the 2,000 listed
training-yard frames (ds_g0_list_v1.json 6e9c2b3b) and runs OWLv2 'a front door' (think_1130/ds_g0_owl_v1.py). Card guards, lab check, 2-min check, 44 GB stop, cpu budget: unchanged.
usage: python3 mk_ds_g0_v1.py <ds_g0_owl_v1.py md5>"""
import hashlib, sys
R = __import__("os").environ.get("FLAMBE_ROOT", "/path/to/flambe") + "/run/"; src = open(R + "lead_ny_pose_frames_anycard_v1.sh").read(); assert hashlib.md5(src.encode()).hexdigest()[:8] == "c6d6e03e", "pose v1 md5"
TM = sys.argv[1]; LM = "6e9c2b3b4a82bb739f8c20ef7a2bb8c1"
L = src.split("\n")
def line(prefix, new):
    idx = [i for i, l in enumerate(L) if l.startswith(prefix)]; assert len(idx) == 1, (prefix, len(idx)); L[idx[0]] = new
def sub(prefix, a, b):
    idx = [i for i, l in enumerate(L) if l.startswith(prefix)]; assert len(idx) == 1 and L[idx[0]].count(a) == 1, (prefix, a); L[idx[0]] = L[idx[0]].replace(a, b)
line("DS=$R/research/01_docs/think_1129/f276_1130/f88_render_poses_v1.py;", "DS=$R/research/01_docs/think_1130/ds_g0_owl_v1.py; O=$G/ds_g0_v1; LOG=$G/ds_g0_v1.log; CN=lh_dsg0; NYR=${FLAMBE_ROOT}_yards_f140; LST=${FLAMBE_SCRATCH}/flambe_cache/ds_g0_v1/ds_g0_list_v1.json   # ds g0")
line("PD=${POSE_DIR:-", "NEXP=2000   # ds g0: frames in the list")
line("chk $DS 923078f3b80c7262b1957e7c56381dd3", f"chk $DS {TM}; chk $LST {LM}   # ds g0")
line("ls $NS/$PD/tracks_*/$PID.npz", "true   # ds g0: no track guard (the list holds the states)")
line("CMD=\"python3 /s/f88_render.py", "CMD=\"python3 /s/ds_g0.py /l/ds_g0_list_v1.json /o 16\"   # ds g0")
line("  echo \"DRY: guards passed (md5 pose tool", "  echo \"DRY: guards passed (md5 ds_g0_owl_v1.py ${TM:0:8} pinned; list ds_g0_list_v1.json ${LM:0:8}, $NEXP frames (4 training yards, 1000 F245 class 0 + 1000 other); OWLv2 from the offline HF cache; no clock guard; no container on the card; $O absent; df >= 20); lab now: $(labon | sed 's/^ *$/none/')\"; echo \"DRY: GPU $CN need 8192 big 0 --cpus 4 : $CMD\"; echo \"DRY: done key line DS_G0_DONE_ALL $NEXP frames\"; exit 0; fi".replace("${TM:0:8}", TM[:8]).replace("${LM:0:8}", LM[:8]))
line("die() { log \"STOP: $*\"; notify \"Worker pose frames STOPPED", "die() { log \"STOP: $*\"; notify \"Worker DS G0 STOPPED: $*\"; exit 1; }")
sub(" -v $G:/g2:ro -v $NYR:$NYR:ro -v $DS:/s/f88_render.py:ro", "-v $DS:/s/f88_render.py:ro", "-v $DS:/s/ds_g0.py:ro -v $(dirname $LST):/l:ro")
line("log \"start: pose frames v1", "log \"start: DS G0 v1 on smi $CARD, $NEXP listed training-yard frames, tool $(md5sum < $DS | cut -c1-8), list $(md5sum < $LST | cut -c1-8), out $O\"")
sub("  if [ $rc = 0 ]; then log", "Worker GPU launch: pose frames $CN", "Worker GPU launch: DS G0 $CN")
sub("  [ $rc = 2 ] && echo \"$out\" | grep -q \"container gone\"", "grep -q POSE_FRAMES_DONE $O/render.log 2>/dev/null && { log \"$CN finished before the 2-min check (POSE_FRAMES_DONE line present)\"", "grep -q DS_G0_RENDER_DONE $O/render.log 2>/dev/null && { log \"$CN finished before the 2-min check (DS_G0_RENDER_DONE line present)\"")
line("ND=$(grep -c POSE_FRAMES_DONE", "ND=$(grep -c \"^DS_G0_RENDER_DONE $NEXP\" $O/render.log 2>/dev/null); NP=$(python3 -c \"import json; print(len(json.load(open('$O/ds_g0_raw.json'))))\" 2>/dev/null)   # ds g0")
line("[ \"$ND\" = 1 ] || die \"POSE_FRAMES_DONE", "[ \"$ND\" = 1 ] || die \"DS_G0_RENDER_DONE $NEXP lines ${ND:-0}, expected 1 (see $O/render.log)\"; [ \"$NP\" = \"$NEXP\" ] || die \"raw rows ${NP:-0}, expected $NEXP\"   # ds g0")
line("log \"POSE_FRAMES_DONE_ALL", "log \"DS_G0_DONE_ALL $NP frames (expected $NEXP); raw $O/ds_g0_raw.json $(md5sum < $O/ds_g0_raw.json | cut -c1-8); sample PNGs $(ls $O/*.png 2>/dev/null | wc -l)\"")
line("notify \"Worker pose frames: POSE_FRAMES_DONE_ALL", "notify \"Worker DS G0: DS_G0_DONE_ALL $NP frames in gate2/ds_g0_v1 (scores unread until the offline threshold grid runs; numbers to Reviewer 1 first)\"")
s = "\n".join(L).replace("#!/usr/bin/env bash\n", "#!/usr/bin/env bash\n# DS G0 v1 (Direction C179, Lead 08:43; DS_PORT_PLAN.md section 5): new file from run/lead_ny_pose_frames_anycard_v1.sh c6d6e03e (not changed), made by research/01_docs/think_1130/mk_ds_g0_v1.py.\n#   Renders the 2,000 listed training-yard frames (ds_g0_list_v1.json 6e9c2b3b) with gate2_multi.policy_frame and runs OWLv2 'a front door' (s10 perception.py, DET_THR 0 in-process) on them.\n#   Out gate2/ds_g0_v1 (ds_g0_raw.json + 40 sample PNGs), container lh_dsg0, done line DS_G0_DONE_ALL. Card [projection]: about 10 card-min. usage: CARD=<0|1> [DRY=1] setsid nohup bash run/lead_ds_g0_anycard_v1.sh. pose v1 header follows.\n", 1)
open(R + "lead_ds_g0_anycard_v1.sh", "w").write(s); print("wrote", hashlib.md5(s.encode()).hexdigest())
