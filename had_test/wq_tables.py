"""LaTeX tables from logs/wq_sweep_<method>_<rule>_<criterion>.json (see wq_sweep.py).
    python wq_tables.py > tables.tex"""
import json
import os

from wq_sweep import ROWS

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
TRACKS = [(m, r, c) for c in ("lambada", "both") for m in ("rtn", "gptq") for r in ("base", "step")]
# values per combo of each slide row (Table "rows" of the report)
VALUES = [768, 18432, 1179648, 786432, 18432, 43008, 1179648, 12288, 256, 24576, 24, 24, 6144,
          1179648, 983040, 983040, 983040, 768]
assert len(VALUES) == len(ROWS)
NAMES = ["Pre-norm Mamba", "A input project", "X input project", "B/C input project",
         r"$\Delta_t$ input project", r"$\lambda_t/\theta_t$ input project", "z input project",
         "X/Z MIMO project", "B/C normalization", "B/C bias", r"$\Delta_t$ bias", "D",
         "Output MIMO project", "Output project", "Gate project", "Up project", "Down project",
         "Pre-norm SwiGLU"]


def load(m, r, c):
    with open(os.path.join(LOGS, f"wq_sweep_{m}_{r}_{c}.json")) as f:
        return json.load(f)


def bits(label):
    return 16 if label == "BF16" else int(label.split()[0][3:])


def short(label):
    return {"BF16": r"\textbf{BF16}"}.get(label, label.split()[0])


def decision_table(res):
    cols = TRACKS
    print(r"\begin{tabular}{rl" + "c" * len(cols) + "}")
    print(r"\toprule")
    print(r" & & \multicolumn{4}{c}{Criterion: LAMBADA} & \multicolumn{4}{c}{Criterion: both} \\")
    print(r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}")
    print(r" & & \multicolumn{2}{c}{RTN} & \multicolumn{2}{c}{GPTQ} & \multicolumn{2}{c}{RTN} & \multicolumn{2}{c}{GPTQ} \\")
    print(r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(lr){9-10}")
    print(r"\# & Slide row & " + " & ".join(r for _, r, _ in cols) + r" \\")
    print(r"\midrule")
    for i, name in enumerate(NAMES):
        cells = [short(res[t]["kept"][i]["kept"]) for t in cols]
        print(f"{i + 1} & {name} & " + " & ".join(cells) + r" \\")
    print(r"\midrule")
    for key, fmt, lab in (("ppl_final", "{:.2f}", "LAMBADA ppl"), ("acc", "{:.1f}", r"LAMBADA acc (\%)"),
                          ("fineweb_ppl_final", "{:.2f}", "FineWeb-Edu ppl"), ("avg_bits", "{:.2f}", "Mean bits")):
        cells = []
        for t in cols:
            r_ = res[t]
            if key == "acc":
                v = 100 * final_acc(r_)
            elif key == "avg_bits":
                v = sum(VALUES[i] * bits(k["kept"]) for i, k in enumerate(r_["kept"])) / sum(VALUES)
            else:
                v = r_[key]
            cells.append(fmt.format(v))
        print(f" & {lab} & " + " & ".join(cells) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def final_acc(r_):
    """Accuracy of the kept configuration: the eval whose ppl equals ppl_final, last one first."""
    for e in reversed(r_["evals"]):
        if abs(e["ppl"] - r_["ppl_final"]) < 1e-9:
            return e["acc"]
    return float("nan")


def log_table(r_):
    """Every evaluation of one run, with pass / fail."""
    print(r"\begin{longtable}{rllrrrc}")
    print(r"\toprule")
    print(r"\# & Slide row & Option & LAMBADA ppl & Acc (\%) & FineWeb-Edu ppl & Kept \\")
    print(r"\midrule \endhead")
    e0 = r_["evals"][0]
    print(f" & none & BF16 & {e0['ppl']:.2f} & {100 * e0['acc']:.1f} & {e0['fineweb_ppl']:.2f} & \\\\")
    for i, tried, _ in replay(r_):
        k = r_["kept"][i]
        for j, e in enumerate(tried):
            mark = r"$\checkmark$" if e["option"] == k["kept"] else ""
            name = f"{i + 1} & {NAMES[i]}" if j == 0 else " & "
            print(f"{name} & {e['option'].replace('group', 'g128')} & {e['ppl']:.2f} & {100 * e['acc']:.1f}"
                  f" & {e['fineweb_ppl']:.2f} & {mark} \\\\")
        if k["kept"] == "BF16":
            print(r" & & \textbf{back to BF16} & & & & $\checkmark$ \\")
    print(r"\bottomrule")
    print(r"\end{longtable}")


def replay(r_):
    """Yield (row index, evals tried for the row, (LAMBADA, FineWeb) ppl kept before the row),
    replaying wq_sweep's decisions: options in order, stop at the first failure."""
    thr, base = r_["threshold"], (r_["ppl_bf16"], r_["fineweb_ppl_bf16"])
    prev, evs = base, iter(r_["evals"][1:])
    for i, k in enumerate(r_["kept"]):
        ref = base if r_["rule"] == "base" else prev
        tried, choice = [], "BF16"
        for _ in ROWS[i][2]:
            e = next(evs)
            tried.append(e)
            if not (e["ppl"] <= thr * ref[0]
                    and (r_["criterion"] == "lambada" or e["fineweb_ppl"] <= thr * ref[1])):
                break
            choice = e["option"]
        assert choice == k["kept"], (i, choice, k["kept"])
        yield i, tried, prev
        prev = (k["ppl_after"], k["fineweb_ppl_after"])
    assert next(evs, None) is None, "evals left over: replay does not match the sweep"


def increments(r_):
    """{row index: {"INT8"/"INT4": (dLAMBADA %, dFineWeb %)}} relative to the configuration kept
    before the row (meaningful for rule step, where every row starts from its own predecessor)."""
    return {i: {e["option"].split()[0]: (100 * (e["ppl"] / prev[0] - 1), 100 * (e["fineweb_ppl"] / prev[1] - 1))
                for e in tried}
            for i, tried, prev in replay(r_)}


def increment_table(res):
    """Per-row cost from the two rule-step runs with criterion both."""
    inc = {m: increments(res[(m, "step", "both")]) for m in ("rtn", "gptq")}
    f = lambda d, o, j: "--" if o not in d else ("0.0" if abs(d[o][j]) < 0.05 else f"{d[o][j]:+.1f}")
    print(r"\begin{tabular}{rlrrrrrr}")
    print(r"\toprule")
    print(r" & & \multicolumn{3}{c}{RTN} & \multicolumn{3}{c}{GPTQ} \\")
    print(r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}")
    print(r" & & INT8 & \multicolumn{2}{c}{INT4} & INT8 & \multicolumn{2}{c}{INT4} \\")
    print(r"\cmidrule(lr){4-5} \cmidrule(lr){7-8}")
    print(r"\# & Slide row & FineWeb & LAMBADA & FineWeb & FineWeb & LAMBADA & FineWeb \\")
    print(r"\midrule")
    for i, name in enumerate(NAMES):
        cells = []
        for m in ("rtn", "gptq"):
            d = inc[m][i]
            cells += [f(d, "INT8", 1), f(d, "INT4", 0), f(d, "INT4", 1)]
        print(f"{i + 1} & {name} & " + " & ".join(cells) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def main():
    res = {t: load(*t) for t in TRACKS}
    for t, r_ in res.items():   # set_row must restore rejected rows exactly
        assert abs(r_["ppl_final_recheck"] - r_["ppl_final"]) < 1e-6 * r_["ppl_final"], t
    print("% decision table")
    decision_table(res)
    print("% increment table")
    increment_table(res)
    for t in TRACKS:
        print(f"% log {t}")
        log_table(res[t])


if __name__ == "__main__":
    main()
