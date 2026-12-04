"""Poster figures -> poster/figs/ (FIG_TARGET=report: one-column versions -> report/figs/).
{speed_success,time_breakdown,token_repeat}.{pdf,png}. Run from the project root.
Reads raw results (cluster only): results/latency2 (same-GPU timing of all methods incl. stock HF and ours, per suite),
results/profile (phase times), success dirs (baseline_openvla, specvla, kerv, kerv_noKF, prevact_full/prev)."""
import glob, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
LAT = os.environ.get("LAT_OUT", "results/latency2")
REPORT = os.environ.get("FIG_TARGET") == "report"  # FIG_TARGET=report -> report/figs, one-column sizes
OUT = "report/figs" if REPORT else "poster/figs"
os.makedirs(OUT, exist_ok=True)
FS = 7 if REPORT else 12  # annotation font size
def size(w, h):  # poster size -> one ICML column (3.25 in)
    return (3.4, 3.4 * h / w) if REPORT else (w, h)
# categorical slots in fixed order (dataviz reference palette, light mode)
C = {"ours": "#2a78d6", "spec": "#eb6834", "r9": "#1baf7a", "kerv": "#eda100", "kerv_noKF": "#e87ba4", "hf": "#008300"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 7.5 if REPORT else 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def txt_success(pattern):
    k = n = 0; groups = {}
    for f in glob.glob(pattern):
        groups.setdefault(f.rsplit("/", 1)[0] + ("" if "/logs/libero" in f else f.split("task")[-1][:2]), []).append(f)
    for fs in groups.values():
        L = open(max(fs)).read()
        k += len(re.findall(r"^Success: True", L, re.M)); n += len(re.findall(r"^Success:", L, re.M))
    return 100 * k / n


def json_success(pattern):
    k = n = 0
    for f in glob.glob(pattern):
        E = json.load(open(f))["episodes"]; k += sum(e["success"] for e in E); n += len(E)
    return 100 * k / n


def lat_steps(method, suite):
    ms = []
    if method.startswith("kerv"):
        for f in glob.glob(f"{LAT}/{method}/{suite}/logs/*/*stats.json"):
            for task in json.load(open(f)).values():
                for ep in task.values():
                    ms += [1000 * (b - a) for a, b in ep[1:]]
    else:
        for f in glob.glob(f"{LAT}/{method}/{suite}_task0.json"):
            for e in json.load(open(f))["episodes"]:
                ms += e["step_ms"][1:]
    return np.mean(ms)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# 1. speed vs success (mean over the 4 suites)
methods = [  # key, label, latency dir, success per suite
    ("hf", "OpenVLA (stock)", "hf", [txt_success(f"results/baseline_openvla/{s}/logs/*.txt") for s in SUITES]),
    ("spec", "Spec-VLA exact", "spec", [json_success(f"results/specvla/spec/{s}_task*.json") for s in SUITES]),
    ("r9", "Spec-VLA relaxed r=9", "relaxed_r9", [json_success(f"results/specvla/relaxed_r9/{s}_task*.json") for s in SUITES]),
    ("kerv", "KERV (as released)", "kerv", [txt_success(f"results/kerv/{s}/logs/*/*.txt") for s in SUITES]),
    ("kerv_noKF", "KERV, Kalman override off", "kerv_noKF", [txt_success(f"results/kerv_noKF/{s}/logs/*/*.txt") for s in SUITES]),
    ("ours", "Ours: previous-action draft", "prev", [json_success(f"results/prevact_full/prev/{s}_t*.json") for s in SUITES]),
]
have_lat = os.path.isdir(f"{LAT}/hf")
rows = []
for key, lab, d, succ in methods:
    sp = [lat_steps("hf", s) / lat_steps(d, s) for s in SUITES] if have_lat else [np.nan] * 4
    rows.append((key, lab, np.mean(sp), np.mean(succ), sp, succ))
    print(f"{lab:32} speedup {np.mean(sp):.2f}x {np.round(sp, 2)}  success {np.mean(succ):.1f} {np.round(succ, 1)}")
json.dump([{"method": r[1], "speedup_mean": r[2], "success_mean": r[3], "speedup": r[4], "success": r[5]} for r in rows],
          open(f"{OUT}/speed_success.json", "w"), indent=1, default=float)
if have_lat:
    fig, ax = plt.subplots(figsize=size(7.5, 5.6))
    ax.grid(color=GRID, lw=1); ax.set_axisbelow(True)
    for key, lab, x, y, _, _ in rows:
        ax.scatter(x, y, s=(140 if key == "ours" else 90) * (0.35 if REPORT else 1), color=C[key], edgecolor="white", linewidth=1 if REPORT else 2, zorder=3)
        off, ha = {"ours": ((0, 12), "center"), "kerv_noKF": ((9, -16), "left")}.get(key, ((9, -4), "left"))
        if REPORT and key == "spec":
            off, ha = ((-7, -3), "right")
        off = tuple(o * (0.6 if REPORT else 1) for o in off)
        ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", color=INK, ha=ha,
                    fontsize=FS, fontweight="bold" if key == "ours" else "normal")
    ax.axvline(1, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.set_xlabel("Speedup vs stock OpenVLA (same A40)" if REPORT else "Speedup vs stock OpenVLA (same A40, higher is better)")
    ax.set_ylabel("LIBERO success, mean of 4 suites (%)")
    ax.set_xlim(0.62 if REPORT else 0.8, max(r[2] for r in rows) + 0.35); ax.set_ylim(50, 78)
    save(fig, "speed_success")

# 2. where the time goes (ms per step, mean over suites)
def prof(mode):
    P = []
    for s in SUITES:
        for e in json.load(open(f"results/profile/{mode}/{s}_task0.json"))["episodes"]:
            P += e["profile"][1:]
    return {k: np.mean([p[k] for p in P]) for k in ("vision", "prefill", "draft", "verify")}
fixed = prof("spec"); vp = fixed["vision"] + fixed["prefill"]
bars = []
if have_lat:
    tot = {m: np.mean([lat_steps(m, s) for s in SUITES]) for m in ("hf", "prev")}
    bars.append(("OpenVLA (stock)", fixed["vision"], fixed["prefill"], 0, tot["hf"] - vp))
for lab, mode in [("Spec-VLA exact", "spec"), ("Spec-VLA r=9", "relaxed_r9")]:
    p = prof(mode); bars.append((lab, p["vision"], p["prefill"], p["draft"], p["verify"]))
if have_lat:
    bars.append(("Ours", fixed["vision"], fixed["prefill"], 0, tot["prev"] - vp))
parts = [("Vision encoder", "#9ec5f4"), ("Prompt prefill", "#5598e7"), ("Drafter", "#eb6834"), ("Decode / verify", "#1c5cab")]
fig, ax = plt.subplots(figsize=size(8, 0.75 * len(bars) + 1.6))
for i, b in enumerate(bars[::-1]):
    left = 0
    for (name, col), v in zip(parts, b[1:]):
        if v > 0:
            ax.barh(i, v, left=left, color=col, edgecolor="white", linewidth=2, height=0.62, label=name if i == 0 or name == "Drafter" else None)
            left += v
    ax.text(left + 4, i, f"{left:.0f} ms", va="center", color=INK, fontsize=FS)
ax.set_yticks(range(len(bars))); ax.set_yticklabels([b[0] for b in bars[::-1]])
ax.set_xlabel("ms per robot step (A40)"); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h))
ax.legend([u[n] for n, _ in parts if n in u], [n for n, _ in parts if n in u], ncol=4, frameon=False,
          loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=FS - 1 if REPORT else 11, handlelength=1 if REPORT else 2, columnspacing=0.8 if REPORT else 2)
save(fig, "time_breakdown")

# 3. how often each action token equals the previous step's token (OpenVLA's own actions, all 2000 episodes)
same = np.zeros(7); n = 0
for f in glob.glob("results/prevact_full/prev/*.json"):
    for e in json.load(open(f))["episodes"]:
        T = np.array([t for t in e["tokens"] if t is not None])
        same += (T[1:] == T[:-1]).sum(0); n += len(T) - 1
rate = 100 * same / n
fig, ax = plt.subplots(figsize=size(7, 3.6))
names = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
ax.bar(names, rate, color=C["ours"], width=0.6, edgecolor="white")
for i, r in enumerate(rate):
    ax.text(i, r + 1.5, f"{r:.0f}%", ha="center", color=INK, fontsize=FS)
ax.set_ylim(0, 105); ax.set_ylabel("token same as previous step (%)"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
save(fig, "token_repeat")
print("repeat rate per dim", np.round(rate, 1), "steps", n)

# 4. numbers for the poster table -> poster/numbers.tex (\SP<method><suite> speedups, \SR<method><suite> success)
mac = {"hf": "Stock", "spec": "SpecExact", "r9": "SpecRnine", "kerv": "Kerv", "kerv_noKF": "KervNoKF", "ours": "Ours"}
suf = ["Spatial", "Object", "Goal", "Long", "Mean"]
lines = ["% generated by scripts/make_figures.py; do not edit"]
for key, lab, x, y, sp, succ in rows:
    for name, v in zip(suf, list(sp) + [x]):
        lines.append(f"\\newcommand{{\\SP{mac[key]}{name}}}{{{'--' if np.isnan(v) else f'{v:.2f}'}}}")
    for name, v in zip(suf, list(succ) + [y]):
        lines.append(f"\\newcommand{{\\SR{mac[key]}{name}}}{{{v:.1f}}}")
for d in ("poster", "report"):  # each folder is self-contained (Overleaf upload)
    open(f"{d}/numbers.tex", "w").write("\n".join(lines) + "\n")
