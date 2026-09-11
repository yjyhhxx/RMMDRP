# ============================================================
# TCGA 外部数据集 5 随机种子 ROC / PR 曲线 — ggsci NPG 风格, 无标题
# 数据: output_dir/tcga_{roc,pr}_coords.csv + tcga_auc_summary.csv
# - 5 条 seed 曲线浅色 + mean 曲线深色粗线(ROC: NPG 红, PR: NPG 蓝)
# - 辅助线: ROC 对角线; PR 随机基线(pos_rate)
# - 图内右下角注释: AUC / AUPRC (mean±sd)
# - 无标题(内容由文件名表达)
# ============================================================

library(data.table)
library(ggplot2)
library(ggsci)
library(patchwork)

# ---- 0. 目录(可通过命令行参数指定, 默认 output_dir) ----
args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else "output_dir"

roc_dt <- fread(file.path(out_dir, "tcga_roc_coords.csv"))
pr_dt  <- fread(file.path(out_dir, "tcga_pr_coords.csv"))
auc_dt <- fread(file.path(out_dir, "tcga_auc_summary.csv"))

seed_levels <- auc_dt[order(seed)]$seed
curve_levels <- c(paste0("seed_", seed_levels), "mean")
roc_dt[, curve := factor(curve, levels = curve_levels)]
pr_dt[,  curve := factor(curve, levels = curve_levels)]

npg_colors <- pal_npg()(2)
npg_blue <- npg_colors[1]   # PR 用 NPG 第一个配色（蓝）
npg_red  <- npg_colors[2]   # ROC 用 NPG 第二个配色（红）

roc_fold <- roc_dt[curve != "mean"]
roc_mean <- roc_dt[curve == "mean"]
pr_fold  <- pr_dt[curve != "mean"]
pr_mean  <- pr_dt[curve == "mean"]

# ---- 1. 注释文本 (mean±sd) ----
auc_label <- sprintf("AUC = %.4f\u00b1%.4f", mean(auc_dt$auc), sd(auc_dt$auc))
pr_label  <- sprintf("AUPRC = %.4f\u00b1%.4f", mean(auc_dt$pr_auc), sd(auc_dt$pr_auc))
pr_base   <- unique(auc_dt$pos_rate)

base_theme <- theme_bw(base_size = 9) +
  theme(
    panel.grid       = element_blank(),
    axis.text        = element_text(size = 6),
    plot.margin      = margin(4, 4, 4, 4)
  )

# ---- 2. ROC 图 ----
p_roc <- ggplot(roc_fold, aes(x = FPR, y = TPR, group = curve)) +
  geom_path(color = npg_red, linewidth = 0.55, alpha = 0.35) +
  geom_path(data = roc_mean, aes(group = curve),
            color = npg_red, linewidth = 1.3, alpha = 1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed",
              color = "grey40", linewidth = 0.3) +
  annotate("text", x = 0.97, y = 0.08, label = auc_label,
           hjust = 1, vjust = 0, size = 2.6, lineheight = 0.9) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(x = "False Positive Rate", y = "True Positive Rate") +
  base_theme

# ---- 3. PR 图 ----
p_pr <- ggplot(pr_fold, aes(x = Recall, y = Precision, group = curve)) +
  geom_path(color = npg_blue, linewidth = 0.55, alpha = 0.35) +
  geom_path(data = pr_mean, aes(group = curve),
            color = npg_blue, linewidth = 1.3, alpha = 1) +
  geom_hline(yintercept = pr_base, linetype = "dashed",
             color = "grey40", linewidth = 0.3) +
  annotate("text", x = 0.97, y = 0.05, label = pr_label,
           hjust = 1, vjust = 0, size = 2.6, lineheight = 0.9) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(x = "Recall", y = "Precision") +
  base_theme

# ---- 4. 保存输出 ----
ggsave(file.path(out_dir, "tcga_roc_all_seeds.png"), p_roc,
       width = 2, height = 2, dpi = 300)
ggsave(file.path(out_dir, "tcga_roc_all_seeds.pdf"), p_roc,
       width = 2, height = 2, device = "pdf")

ggsave(file.path(out_dir, "tcga_pr_all_seeds.png"), p_pr,
       width = 2, height = 2, dpi = 300)
ggsave(file.path(out_dir, "tcga_pr_all_seeds.pdf"), p_pr,
       width = 2, height = 2, device = "pdf")

# ---- 5. 组合图 (ROC + PR) ----
p_comb <- p_roc | p_pr +
  plot_annotation(tag_levels = "A")

ggsave(file.path(out_dir, "tcga_roc_pr_combined.png"), p_comb,
       width = 4, height = 2, dpi = 300)
ggsave(file.path(out_dir, "tcga_roc_pr_combined.pdf"), p_comb,
       width = 4, height = 2, device = "pdf")

cat("\nDone! Figures saved to", out_dir, "\n")
