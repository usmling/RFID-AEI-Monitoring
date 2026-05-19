from pathlib import Path
import csv, random, statistics
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

def run_prototype(output_dir="rfid_aei_output"):
    out = Path(output_dir)
    out.mkdir(exist_ok=True)
    random.seed(42)
    rows = []
    start = datetime(2026, 3, 28, 8, 0, 0)
    tags = [f"TAG-{i:03d}" for i in range(1, 13)]
    for idx in range(240):
        ts = start + timedelta(seconds=30 * idx)
        for tag in tags:
            rr = random.uniform(18, 24)
            dt = random.uniform(0.8, 1.2)
            condition = "normal"
            if tag in {"TAG-003", "TAG-007"} and 70 <= idx <= 120:
                rr *= random.uniform(0.35, 0.65)
                dt *= random.uniform(1.6, 2.4)
                condition = "orientation_shift"
            if tag == "TAG-010" and 140 <= idx <= 210:
                rr *= random.uniform(0.2, 0.55)
                dt *= random.uniform(1.8, 3.0)
                condition = "interference"
            rows.append({"timestamp": ts.isoformat(), "tag_id": tag, "read_rate": round(rr,3), "delta_t": round(dt,3), "condition": condition})
    by_tag = {}
    for r in rows:
        by_tag.setdefault(r["tag_id"], []).append(r)
    for tag, seq in by_tag.items():
        hist_rr, hist_dt, prev_aei = [], [], None
        for r in seq:
            rr, dt = r["read_rate"], r["delta_t"]
            mean_rr = statistics.mean(hist_rr[-12:] if hist_rr else [rr])
            mean_dt = statistics.mean(hist_dt[-12:] if hist_dt else [dt])
            rsdc = abs(rr - mean_rr) / max(mean_rr, 1e-6)
            cfcc = abs(dt - mean_dt) / max(mean_dt, 1e-6)
            raw = 0.6 * rsdc + 0.4 * cfcc
            aei = raw if prev_aei is None else 0.35 * raw + 0.65 * prev_aei
            prev_aei = aei
            r["rsdc"], r["cfcc"], r["aei"] = round(rsdc,4), round(cfcc,4), round(aei,4)
            r["state"] = "Healthy" if aei < 0.18 else ("Warning" if aei < 0.35 else "Critical")
            hist_rr.append(rr); hist_dt.append(dt)
    with (out/"aei_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    plt.figure(figsize=(10,4))
    for tag in ["TAG-003","TAG-007","TAG-010","TAG-001"]:
        seq = by_tag[tag]
        x = [datetime.fromisoformat(r["timestamp"]) for r in seq]
        y = [r["aei"] for r in seq]
        plt.plot(x, y, label=tag)
    plt.axhline(0.18, linestyle="--"); plt.axhline(0.35, linestyle="--")
    plt.title("AEI Trend Monitoring"); plt.xlabel("Time"); plt.ylabel("AEI"); plt.legend(); plt.tight_layout()
    plt.savefig(out/"aei_trends.png", dpi=180); plt.close()
    return out

if __name__ == "__main__":
    print(run_prototype().resolve())
