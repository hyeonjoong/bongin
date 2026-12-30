"""A report that shows what was tried, what was promised and what held up."""

from __future__ import annotations

from .desk import Desk


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _num(x) -> str:
    return f"{x:.4g}"


def _effect(r: dict) -> str:
    s = f"{_num(r['estimate'])} ({r['estimate_is']})"
    if r.get("ci95"):
        s += f", 95% CI {_num(r['ci95'][0])} to {_num(r['ci95'][1])}"
    return s


def _n(r: dict) -> str:
    return " and ".join(map(str, r["n"])) if isinstance(r["n"], list) else str(r["n"])


def spell(plan: dict) -> str:
    t = plan["test"]
    y = f"log {plan['outcome']}" if plan.get("log_outcome") else plan["outcome"]
    if t in ("welch", "mannwhitney", "fisher", "paired"):
        s = f"{t}: {y}, {plan['group']} {plan['levels'][0]} against {plan['levels'][1]}"
        s += f", paired by {plan['unit']}" if t == "paired" else ""
    else:
        s = f"{t}: {y} on {plan['predictor']}"
        s += f", adjusted for {', '.join(plan['covariates'])}" if plan.get("covariates") else ""
    if plan["where"]:
        s += ", where " + " and ".join(f"{w['column']} {w['op']} {', '.join(w['value']) if isinstance(w['value'], list) else w['value']}" for w in plan["where"])
    return s + ("" if plan["alternative"] == "two-sided" else f", one-sided ({plan['alternative']})")


def markdown(desk: Desk) -> str:
    head = desk.verify()
    m, log, opened = desk.meta, desk.log(), desk.opened
    withdrawn = [e["body"] for e in log if e["kind"] == "withdrawn"]
    first = next((e["seq"] for e in log if e["kind"] == "opened"), None)
    tried = [e for e in log if e["kind"] == "tried"]
    late = [e for e in tried if first and e["seq"] > first]
    out = [
        f"# Analysis record for {m['source']}", "",
        f"- Rows: {m['rows']['explore']} open for exploration, {m['rows']['sealed']} sealed",
        f"- Units: {m['units']['explore']} open, {m['units']['sealed']} sealed" + (f" (by {m['unit']})" if m["unit"] else " (one per row)"),
        f"- Tests tried through the desk before opening: {len(tried) - len(late)}",
        f"- Plans registered: {len(desk.plans()) + len(withdrawn)}, withdrawn: {len(withdrawn)}",
        f"- Family-wise error rate: {m['alpha']:g}, Holm correction over the plans that were opened",
        f"- Log head: {head}", "",
    ]
    if not opened:
        out += ["The seal is still closed. Nothing here is confirmed yet.", ""]
    else:
        held = sum(r["confirmed"] for r in opened["results"])
        out += [f"Opened once, {opened['ts']}. {held} of {len(opened['results'])} plans held up on the sealed rows.", ""]
    results = {r["id"]: r for r in opened["results"]} if opened else {}
    for p in desk.plans():
        out += [f"## {p['id']}. {p['plan']['question']}", "", f"- Test: {spell(p['plan'])}", f"- Registered: {p['ts']}",
                f"- Open rows: {_effect(p['explore'])}, {_p(p['explore']['p'])}, n = {_n(p['explore'])}"]
        r = results.get(p["id"])
        if r and "not_testable" in r:
            out.append(f"- Sealed rows: not testable. {r['not_testable']}")
        elif r:
            out += [f"- Sealed rows: {_effect(r)}, {_p(r['p'])}, Holm {_p(r['p_holm'])}, n = {_n(r)}",
                    f"- Verdict: {'confirmed' if r['confirmed'] else 'not confirmed'}"]
        out.append("")
    if withdrawn:
        out += ["## Withdrawn before opening", ""] + [f"- {w['id']}: {w['reason']}" for w in withdrawn] + [""]
    if late:
        out += [f"{len(late)} more tests were tried after opening. They are exploratory.", ""]
    out += ["An open-row p value describes a pattern someone went looking for. Only the sealed-row result tests it.", ""]
    return "\n".join(out)
