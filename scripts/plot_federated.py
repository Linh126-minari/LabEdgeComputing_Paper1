"""
Publication-Quality Plotter for Federated Offloading (AF-CDRL vs FedAvg)
========================================================================
Hỗ trợ đọc dữ liệu thông minh từ 3 nguồn:
1. File fed_training_history.json ở thư mục chính.
2. File fed_training_history.json ở thư mục con outputs/CSO-Sim-Framework/.
3. Tự động đọc và parse trực tiếp từ file log (train.log, af_cdrl.log, fedavg.log) nếu chưa có json.
"""
import sys
import re
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "figure.titlesize": 14,
    "lines.linewidth": 2.2,
    "grid.alpha": 0.35,
})

COLORS = {
    "af_cdrl": "#d62728",    # Đỏ (Proposed AF-CDRL - Async)
    "fedavg": "#1f77b4",     # Xanh (Baseline FedAvg - Sync)
}
LABELS = {
    "af_cdrl": "AF-CDRL (Đề xuất - Async)",
    "fedavg": "FedAvg (Baseline - Sync)",
}


def parse_log_file(log_path: Path):
    """Parse dữ liệu từ file log (train.log, af_cdrl.log, fedavg.log) khi chưa có file json."""
    train_pattern = re.compile(r"\[Fed\]\s+Ep\s+(\d+)\s+\|\s+Avg Reward:\s+([-\d.]+)\s+\|\s+Avg Loss:\s+([-\d.]+)\s+\|\s+Avg Viol_T:\s+([-\d.]+)")
    eval_pattern = re.compile(r"\[Fed Eval\]\s+Ep\s+(\d+)\s+\|\s+Reward=([-\d.]+),\s+Delay=([-\d.]+)s,\s+Viol=([-\d.]+)%")

    training, evaluation = [], []
    try:
        content = log_path.read_text(encoding="utf-8", errors="ignore")
        for m in train_pattern.finditer(content):
            ep = int(m.group(1))
            if not any(x["episode"] == ep for x in training):
                training.append({
                    "episode": ep,
                    "avg_reward": float(m.group(2)),
                    "avg_loss": float(m.group(3)),
                    "avg_viol_T": float(m.group(4)),
                })
        for m in eval_pattern.finditer(content):
            ep = int(m.group(1))
            if not any(x["episode"] == ep for x in evaluation):
                evaluation.append({
                    "episode": ep,
                    "avg_reward": float(m.group(2)),
                    "avg_delay": float(m.group(3)),
                    "deadline_violation_rate": float(m.group(4)) / 100.0,
                })
        training.sort(key=lambda x: x["episode"])
        evaluation.sort(key=lambda x: x["episode"])
    except Exception as e:
        print(f"Lỗi đọc log {log_path}: {e}")
    return training, evaluation


def load_history(folder: Path, alt_log_file: Path = None):
    """
    Tìm dữ liệu lịch sử huấn luyện:
    1. Kiểm tra folder/fed_training_history.json
    2. Tìm trong thư mục con (folder/**/fed_training_history.json)
    3. Nếu không có json, đọc từ train.log trong folder hoặc alt_log_file
    """
    # 1. Tìm file json trực tiếp
    json_candidates = list(folder.glob("**/fed_training_history.json"))
    if json_candidates:
        target_json = json_candidates[0]
        try:
            with open(target_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"✓ Đã nạp dữ liệu từ: {target_json}")
            return data.get("training", []), data.get("evaluation", []), data.get("fed_rounds", [])
        except Exception as e:
            print(f"Lỗi đọc {target_json}: {e}")

    # 2. Nếu không có json, tìm file log để parse
    log_candidates = list(folder.glob("**/*.log"))
    if alt_log_file and alt_log_file.exists():
        log_candidates.insert(0, alt_log_file)

    for log_f in log_candidates:
        training, evaluation = parse_log_file(log_f)
        if training:
            print(f"✓ Đã trích xuất {len(training)} episodes từ file log: {log_f}")
            return training, evaluation, []

    print(f"Warning: Không tìm thấy cả JSON lẫn log trong {folder}")
    return None, None, None


def plot_federated_comparison(fed_runs_dir: Path, out_dir: Path, drive_dir: Path = None, window: int = 5):
    out_dir.mkdir(parents=True, exist_ok=True)
    
    dir_async = fed_runs_dir / "af_cdrl_proposed"
    dir_sync = fed_runs_dir / "fedavg_sync"
    
    log_async = (drive_dir / "af_cdrl.log") if drive_dir else None
    log_sync = (drive_dir / "fedavg.log") if drive_dir else None

    train_a, eval_a, rounds_a = load_history(dir_async, log_async)
    train_s, eval_s, rounds_s = load_history(dir_sync, log_sync)
    
    if not train_a or not train_s:
        print("Chưa đủ dữ liệu để vẽ (cần dữ liệu của cả af_cdrl_proposed và fedavg_sync).")
        return

    df_train_a = pd.DataFrame(train_a)
    df_train_s = pd.DataFrame(train_s)
    df_eval_a = pd.DataFrame(eval_a) if eval_a else pd.DataFrame()
    df_eval_s = pd.DataFrame(eval_s) if eval_s else pd.DataFrame()

    fig, axs = plt.subplots(2, 2, figsize=(15, 11))

    # Subplot 1 (Top-Left): Training Reward
    ax1 = axs[0, 0]
    ax1.plot(df_train_s["episode"], df_train_s["avg_reward"], color=COLORS["fedavg"], alpha=0.25, lw=1.0)
    ax1.plot(df_train_a["episode"], df_train_a["avg_reward"], color=COLORS["af_cdrl"], alpha=0.25, lw=1.0)
    smooth_s = df_train_s["avg_reward"].rolling(window, min_periods=1).mean()
    smooth_a = df_train_a["avg_reward"].rolling(window, min_periods=1).mean()
    ax1.plot(df_train_s["episode"], smooth_s, color=COLORS["fedavg"], label=LABELS["fedavg"], linestyle="--")
    ax1.plot(df_train_a["episode"], smooth_a, color=COLORS["af_cdrl"], label=LABELS["af_cdrl"], linestyle="-")
    ax1.set_title("Hội tụ Phần thưởng Huấn luyện (Training Reward)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Average Reward")
    ax1.legend(loc="lower right")

    # Subplot 2 (Top-Right): Loss
    ax2 = axs[0, 1]
    loss_smooth_s = df_train_s["avg_loss"].rolling(window, min_periods=1).mean()
    loss_smooth_a = df_train_a["avg_loss"].rolling(window, min_periods=1).mean()
    ax2.plot(df_train_s["episode"], loss_smooth_s, color=COLORS["fedavg"], label=LABELS["fedavg"], linestyle="--")
    ax2.plot(df_train_a["episode"], loss_smooth_a, color=COLORS["af_cdrl"], label=LABELS["af_cdrl"], linestyle="-")
    ax2.set_title("Hội tụ Hàm mất mát Q-Network (Bellman Loss)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Mean Squared Loss")
    ax2.legend(loc="upper right")

    # Subplot 3 (Bottom-Left): Deadline Violation Rate
    ax3 = axs[1, 0]
    if not df_eval_a.empty and not df_eval_s.empty:
        ax3.plot(df_eval_s["episode"], df_eval_s["deadline_violation_rate"] * 100, color=COLORS["fedavg"], marker="s", markersize=6, label=LABELS["fedavg"], linestyle="--")
        ax3.plot(df_eval_a["episode"], df_eval_a["deadline_violation_rate"] * 100, color=COLORS["af_cdrl"], marker="o", markersize=6, label=LABELS["af_cdrl"], linestyle="-")
    else:
        # Fallback to train viol_T
        ax3.plot(df_train_s["episode"], df_train_s["avg_viol_T"].rolling(window, min_periods=1).mean() * 100, color=COLORS["fedavg"], label=LABELS["fedavg"] + " (train)", linestyle="--")
        ax3.plot(df_train_a["episode"], df_train_a["avg_viol_T"].rolling(window, min_periods=1).mean() * 100, color=COLORS["af_cdrl"], label=LABELS["af_cdrl"] + " (train)", linestyle="-")
    ax3.axhline(5.0, color="darkred", linestyle=":", lw=1.8, label=r"Ngưỡng an toàn $\delta_T = 5.0\%$")
    ax3.set_title("Tỷ lệ Vi phạm Hạn chót (Deadline Violation Rate)")
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Violation Rate (%)")
    ax3.set_ylim(bottom=0.0)
    ax3.legend(loc="upper right")

    # Subplot 4 (Bottom-Right): Average Delay
    ax4 = axs[1, 1]
    if not df_eval_a.empty and not df_eval_s.empty:
        ax4.plot(df_eval_s["episode"], df_eval_s["avg_delay"], color=COLORS["fedavg"], marker="s", markersize=6, label=LABELS["fedavg"], linestyle="--")
        ax4.plot(df_eval_a["episode"], df_eval_a["avg_delay"], color=COLORS["af_cdrl"], marker="o", markersize=6, label=LABELS["af_cdrl"], linestyle="-")
        ax4.set_title("Độ trễ Hoàn thành Tác vụ Trung bình (Task Delay)")
        ax4.set_xlabel("Episode")
        ax4.set_ylabel("Delay (seconds)")
        ax4.legend(loc="upper right")
    else:
        # Nếu chưa có eval delay, vẽ số vòng liên kết hoặc viol_E
        ax4.plot(df_train_s["episode"], df_train_s.get("avg_viol_E", [0]*len(df_train_s)), color=COLORS["fedavg"], label=LABELS["fedavg"], linestyle="--")
        ax4.plot(df_train_a["episode"], df_train_a.get("avg_viol_E", [0]*len(df_train_a)), color=COLORS["af_cdrl"], label=LABELS["af_cdrl"], linestyle="-")
        ax4.set_title("Vi phạm Ràng buộc Năng lượng (Energy Violation)")
        ax4.set_xlabel("Episode")
        ax4.set_ylabel("Energy Excess (J)")
        ax4.legend(loc="upper right")

    fig.tight_layout()
    plot_path = out_dir / "fig4_af_cdrl_vs_fedavg.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"✓ Đã lưu biểu đồ đối sánh chất lượng cao: {plot_path}")

    # Bảng tổng hợp
    tail_n = min(15, len(df_train_a), len(df_train_s))
    summary_data = [
        {
            "Khung Thuật toán": "FedAvg (Baseline - Sync)",
            "Reward Cuối kỳ": f"{df_train_s['avg_reward'].tail(tail_n).mean():.2f} ± {df_train_s['avg_reward'].tail(tail_n).std():.2f}",
            "Loss Cuối kỳ": f"{df_train_s['avg_loss'].tail(tail_n).mean():.4f}",
            "Tỷ lệ Vi phạm T": f"{(df_eval_s['deadline_violation_rate'].tail(2).mean() * 100):.2f}%" if not df_eval_s.empty else f"{(df_train_s['avg_viol_T'].tail(tail_n).mean() * 100):.2f}%",
            "Độ trễ Task (s)": f"{df_eval_s['avg_delay'].tail(2).mean():.4f}s" if not df_eval_s.empty else "N/A",
        },
        {
            "Khung Thuật toán": "AF-CDRL (Đề xuất - Async)",
            "Reward Cuối kỳ": f"{df_train_a['avg_reward'].tail(tail_n).mean():.2f} ± {df_train_a['avg_reward'].tail(tail_n).std():.2f}",
            "Loss Cuối kỳ": f"{df_train_a['avg_loss'].tail(tail_n).mean():.4f}",
            "Tỷ lệ Vi phạm T": f"{(df_eval_a['deadline_violation_rate'].tail(2).mean() * 100):.2f}%" if not df_eval_a.empty else f"{(df_train_a['avg_viol_T'].tail(tail_n).mean() * 100):.2f}%",
            "Độ trễ Task (s)": f"{df_eval_a['avg_delay'].tail(2).mean():.4f}s" if not df_eval_a.empty else "N/A",
        },
    ]
    df_summary = pd.DataFrame(summary_data)
    csv_path = out_dir / "table_federated_comparison.csv"
    df_summary.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print("\n--- BẢNG TỔNG HỢP SO SÁNH HỘI TỤ LIÊN KẾT (FEDERATED SUMMARY) ---")
    print(df_summary.to_string(index=False))
    print(f"✓ Đã lưu bảng số liệu: {csv_path}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, default="runs_federated")
    parser.add_argument("--out-dir", type=str, default="plots")
    parser.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/vec_paper1")
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args()

    fed_runs = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    plot_federated_comparison(fed_runs, out_dir, drive_dir=drive_dir, window=args.window)


if __name__ == "__main__":
    main()
