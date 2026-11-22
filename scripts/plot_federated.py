"""
Publication-Quality Plotter for Federated Offloading (AF-CDRL vs FedAvg)
========================================================================
Đọc file fed_training_history.json từ runs_federated/af_cdrl_proposed và runs_federated/fedavg_sync:
1. Fig 4: Đối sánh toàn diện 4 chỉ số hội tụ (Reward, Loss, Deadline Violation, Average Delay)
   - Chuẩn IEEE Transactions (DPI 300, rolling average mượt, ngưỡng an toàn delta_T = 5%)
2. Bảng tổng hợp số liệu hội tụ cuối kỳ (Final Convergence Summary Table)
"""
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Thiết lập style bài báo khoa học chuẩn IEEE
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
    "af_cdrl": "#d62728",    # Đỏ nổi bật (Proposed AF-CDRL - Async)
    "fedavg": "#1f77b4",     # Xanh dương (Baseline FedAvg - Sync)
}
LABELS = {
    "af_cdrl": "AF-CDRL (Đề xuất - Async)",
    "fedavg": "FedAvg (Baseline - Sync)",
}


def load_history(folder: Path):
    history_file = folder / "fed_training_history.json"
    if not history_file.exists():
        print(f"Warning: Không tìm thấy file {history_file}")
        return None, None, None
    try:
        with open(history_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("training", []), data.get("evaluation", []), data.get("fed_rounds", [])
    except Exception as e:
        print(f"Lỗi đọc {history_file}: {e}")
        return None, None, None


def plot_federated_comparison(fed_runs_dir: Path, out_dir: Path, window: int = 5):
    out_dir.mkdir(parents=True, exist_ok=True)
    
    dir_async = fed_runs_dir / "af_cdrl_proposed"
    dir_sync = fed_runs_dir / "fedavg_sync"
    
    train_a, eval_a, rounds_a = load_history(dir_async)
    train_s, eval_s, rounds_s = load_history(dir_sync)
    
    if not train_a or not train_s:
        print("Chưa đủ dữ liệu huấn luyện của cả 2 mô hình để vẽ biểu đồ.")
        return

    df_train_a = pd.DataFrame(train_a)
    df_train_s = pd.DataFrame(train_s)
    df_eval_a = pd.DataFrame(eval_a)
    df_eval_s = pd.DataFrame(eval_s)

    fig, axs = plt.subplots(2, 2, figsize=(15, 11))

    # =========================================================================
    # Subplot 1 (Top-Left): Training Reward Convergence
    # =========================================================================
    ax1 = axs[0, 0]
    # Raw curves semi-transparent
    ax1.plot(df_train_s["episode"], df_train_s["avg_reward"], color=COLORS["fedavg"], alpha=0.25, lw=1.0)
    ax1.plot(df_train_a["episode"], df_train_a["avg_reward"], color=COLORS["af_cdrl"], alpha=0.25, lw=1.0)
    # Rolling smoothed curves
    smooth_s = df_train_s["avg_reward"].rolling(window, min_periods=1).mean()
    smooth_a = df_train_a["avg_reward"].rolling(window, min_periods=1).mean()
    ax1.plot(df_train_s["episode"], smooth_s, color=COLORS["fedavg"], label=LABELS["fedavg"], linestyle="--")
    ax1.plot(df_train_a["episode"], smooth_a, color=COLORS["af_cdrl"], label=LABELS["af_cdrl"], linestyle="-")
    ax1.set_title("Hội tụ Phần thưởng Huấn luyện (Training Reward)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Average Reward")
    ax1.legend(loc="lower right")

    # =========================================================================
    # Subplot 2 (Top-Right): Neural Network Training Loss
    # =========================================================================
    ax2 = axs[0, 1]
    loss_smooth_s = df_train_s["avg_loss"].rolling(window, min_periods=1).mean()
    loss_smooth_a = df_train_a["avg_loss"].rolling(window, min_periods=1).mean()
    ax2.plot(df_train_s["episode"], loss_smooth_s, color=COLORS["fedavg"], label=LABELS["fedavg"], linestyle="--")
    ax2.plot(df_train_a["episode"], loss_smooth_a, color=COLORS["af_cdrl"], label=LABELS["af_cdrl"], linestyle="-")
    ax2.set_title("Hội tụ Hàm mất mát Q-Network (Bellman Loss)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Mean Squared Loss")
    ax2.legend(loc="upper right")

    # =========================================================================
    # Subplot 3 (Bottom-Left): Deadline Violation Rate (Evaluation)
    # =========================================================================
    ax3 = axs[1, 0]
    ep_eval_s = df_eval_s["episode"]
    viol_eval_s = df_eval_s["deadline_violation_rate"] * 100
    ep_eval_a = df_eval_a["episode"]
    viol_eval_a = df_eval_a["deadline_violation_rate"] * 100

    ax3.plot(ep_eval_s, viol_eval_s, color=COLORS["fedavg"], marker="s", markersize=6, label=LABELS["fedavg"], linestyle="--")
    ax3.plot(ep_eval_a, viol_eval_a, color=COLORS["af_cdrl"], marker="o", markersize=6, label=LABELS["af_cdrl"], linestyle="-")
    ax3.axhline(5.0, color="darkred", linestyle=":", lw=1.8, label=r"Ngưỡng an toàn $\delta_T = 5.0\%$")
    ax3.set_title("Tỷ lệ Vi phạm Hạn chót (Deadline Violation Rate)")
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Violation Rate (%)")
    ax3.set_ylim(bottom=0.0)
    ax3.legend(loc="upper right")

    # =========================================================================
    # Subplot 4 (Bottom-Right): Average Task Completion Delay
    # =========================================================================
    ax4 = axs[1, 1]
    delay_s = df_eval_s["avg_delay"]
    delay_a = df_eval_a["avg_delay"]
    ax4.plot(ep_eval_s, delay_s, color=COLORS["fedavg"], marker="s", markersize=6, label=LABELS["fedavg"], linestyle="--")
    ax4.plot(ep_eval_a, delay_a, color=COLORS["af_cdrl"], marker="o", markersize=6, label=LABELS["af_cdrl"], linestyle="-")
    ax4.set_title("Độ trễ Hoàn thành Tác vụ Trung bình (Task Delay)")
    ax4.set_xlabel("Episode")
    ax4.set_ylabel("Delay (seconds)")
    ax4.legend(loc="upper right")

    fig.tight_layout()
    plot_path = out_dir / "fig4_af_cdrl_vs_fedavg.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"✓ Đã lưu biểu đồ so sánh chất lượng cao tại: {plot_path}")

    # =========================================================================
    # In Bảng Tổng hợp Số liệu Hội tụ (Cuối kỳ: 20 episodes cuối)
    # =========================================================================
    tail_n = min(20, len(df_train_a), len(df_train_s))
    summary_data = [
        {
            "Khung Thuật toán": "FedAvg (Baseline - Sync)",
            "Reward Cuối kỳ": f"{df_train_s['avg_reward'].tail(tail_n).mean():.2f} ± {df_train_s['avg_reward'].tail(tail_n).std():.2f}",
            "Loss Cuối kỳ": f"{df_train_s['avg_loss'].tail(tail_n).mean():.4f}",
            "Tỷ lệ Vi phạm T": f"{(df_eval_s['deadline_violation_rate'].tail(3).mean() * 100):.2f}%",
            "Độ trễ Task (s)": f"{df_eval_s['avg_delay'].tail(3).mean():.4f}s",
            "Số Vòng Liên kết": f"{len(rounds_s)}",
        },
        {
            "Khung Thuật toán": "AF-CDRL (Đề xuất - Async)",
            "Reward Cuối kỳ": f"{df_train_a['avg_reward'].tail(tail_n).mean():.2f} ± {df_train_a['avg_reward'].tail(tail_n).std():.2f}",
            "Loss Cuối kỳ": f"{df_train_a['avg_loss'].tail(tail_n).mean():.4f}",
            "Tỷ lệ Vi phạm T": f"{(df_eval_a['deadline_violation_rate'].tail(3).mean() * 100):.2f}%",
            "Độ trễ Task (s)": f"{df_eval_a['avg_delay'].tail(3).mean():.4f}s",
            "Số Vòng Liên kết": f"{len(rounds_a)}",
        },
    ]
    df_summary = pd.DataFrame(summary_data)
    csv_path = out_dir / "table_federated_comparison.csv"
    df_summary.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print("\n--- BẢNG TỔNG HỢP SO SÁNH HỘI TỤ LIÊN KẾT (FEDERATED SUMMARY) ---")
    print(df_summary.to_string(index=False))
    print(f"✓ Đã lưu bảng số liệu vào: {csv_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ đối sánh AF-CDRL vs FedAvg chuẩn bài báo khoa học.")
    parser.add_argument("--runs-dir", type=str, default="runs_federated", help="Thư mục chứa kết quả runs federated")
    parser.add_argument("--out-dir", type=str, default="plots", help="Thư mục xuất ảnh đồ thị")
    parser.add_argument("--window", type=int, default=5, help="Cửa sổ làm mượt đường cong (rolling mean)")
    args = parser.parse_args()

    fed_runs = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    plot_federated_comparison(fed_runs, out_dir, window=args.window)


if __name__ == "__main__":
    main()
