# ==============================================================================
# 主调度脚本：多组学预处理并导出至 CSV 供 Python 图网络训练
# ==============================================================================

# 1. 载入核心预处理函数（假设你把前一步的函数保存在了当前目录的 preprocessing.R 中）
#source("preprocessing.R")
library(matrixStats) # 用于高效计算行/列方差，若未安装可运行 install.packages("matrixStats")

preprocess_single_omics <- function(X_train, X_test, y_train, variance_threshold, top_k, omics_name = "Omics") {
  # 确保输入是矩阵格式 (samples x features)
  X_train <- as.matrix(X_train)
  X_test <- as.matrix(X_test)
  y_train <- as.factor(y_train) # 标签必须是因子型（Factor）用于 ANOVA
  
  cat(sprintf("\n--- 开始处理组学: %s ---\n", omics_name))
  cat(sprintf("原始训练集维度: %d 样本, %d 特征\n", nrow(X_train), ncol(X_train)))
  
  # ==========================================
  # 阶段 1: 无监督方差过滤 (Variance Filtering)
  # ==========================================
  # 计算每列（每个特征）在训练集上的方差
  train_variances <- colVars(X_train)
  
  # 找出方差大于阈值的列索引
  keep_indices <- which(train_variances > variance_threshold)
  
  if (length(keep_indices) == 0) {
    stop("错误: 方差阈值过高，没有特征保留下来！")
  }
  
  X_train_filtered <- X_train[, keep_indices, drop = FALSE]
  X_test_filtered <- X_test[, keep_indices, drop = FALSE]
  cat(sprintf("阶段 1 (方差过滤 > %g) 后保留特征数: %d\n", variance_threshold, ncol(X_train_filtered)))
  
  # 如果剩余特征数少于目标 top_k，则全部保留
  actual_top_k <- min(top_k, ncol(X_train_filtered))
  if (actual_top_k < top_k) {
    warning(sprintf("警告: 剩余特征数少于 %d，将保留全部 %d 个剩余特征。", top_k, actual_top_k))
  }
  
  # ==========================================
  # 阶段 2: 监督式 ANOVA F-Value 筛选
  # ==========================================
  cat("正在计算 ANOVA F-值...\n")
  
  # 矩阵化快速计算单因素方差分析 F 值的函数（比循环快数百倍）
  compute_anova_f <- function(mat, groups) {
    # 转换为因子和数值
    g <- as.numeric(groups)
    k <- length(unique(g))
    n <- length(g)
    
    # 计算全局均值和分组均值
    grand_mean <- colMeans2(mat)
    group_means <- matrix(0, nrow=k, ncol=ncol(mat))
    group_sizes <- numeric(k)
    
    for(i in 1:k) {
      idx <- which(g == i)
      group_sizes[i] <- length(idx)
      if(group_sizes[i] > 0) {
        group_means[i, ] <- colMeans2(mat[idx, , drop=FALSE])
      }
    }
    
    # 计算组间平方和 (SSB)
    ssb <- numeric(ncol(mat))
    for(i in 1:k) {
      ssb <- ssb + group_sizes[i] * (group_means[i, ] - grand_mean)^2
    }
    df_between <- k - 1
    msb <- ssb / df_between
    
    # 计算组内平方和 (SSW) 和 总平方和 (SST)
    # SST = colSums2((mat - grand_mean)^2)
    # 我们可以通过总方差快速算出 SST
    sst <- colVars(mat) * (n - 1)
    ssw <- sst - ssb
    df_within <- n - k
    msw <- ssw / df_within
    
    # 计算 F 值，处理分母为 0 的极端噪声特征
    f_scores <- msb / msw
    f_scores[is.nan(f_scores) | is.infinite(f_scores)] <- 0
    return(f_scores)
  }
  
  # 在过滤后的训练集上计算 F 值
  f_scores <- compute_anova_f(X_train_filtered, y_train)
  
  # 按照 F 值从大到小排序，提取前 K 个特征
  top_k_indices <- order(f_scores, decreasing = TRUE)[1:actual_top_k]
  
  X_train_selected <- X_train_filtered[, top_k_indices, drop = FALSE]
  X_test_selected <- X_test_filtered[, top_k_indices, drop = FALSE]
  cat(sprintf("阶段 2 (ANOVA Top-%d) 特征提取完成。\n", actual_top_k))
  
  # ==========================================
  # 冗余检查: 第一主成分 (PC1) 方差解释率验证
  # ==========================================
  # 仅在训练集上做 PCA
  pca_res <- prcomp(X_train_selected, center = TRUE, scale. = FALSE)
  # 计算方差解释率
  vars <- pca_res$sdev^2
  pc1_variance <- vars[1] / sum(vars)
  
  cat(sprintf("💡 冗余验证: 选定特征的 PC1 方差解释率为: %.4f\n", pc1_variance))
  if (pc1_variance >= 0.50) {
    warning(sprintf("⚠️ 警告: PC1 解释率 >= 50%% (%.2f)，所选特征可能存在高度冗余！", pc1_variance))
  } else {
    cat("✅ 检查通过: PC1 解释率 < 50%，特征集具备多样性。\n")
  }
  
  # ==========================================
  # 线性缩放: 归一化至 [0, 1] 空间 (MinMax Scaling)
  # ==========================================
  # 严格利用训练集的 min 和 max 来缩放训练集和测试集
  train_mins <- colMins(X_train_selected)
  train_maxs <- colMaxs(X_train_selected)
  train_ranges <- train_maxs - train_mins
  
  # 避免分母为 0 的情况（如果某个特征值完全相同）
  train_ranges[train_ranges == 0] <- 1
  
  # 归一化训练集
  X_train_scaled <- t((t(X_train_selected) - train_mins) / train_ranges)
  # 归一化测试集（使用训练集的统计量）
  X_test_scaled <- t((t(X_test_selected) - train_mins) / train_ranges)
  
  # 返回一个包含处理后数据的 List
  return(list(train = X_train_scaled, test = X_test_scaled))
}


# 2. 【模拟/读取你的原始数据】 
# 请将下面这一段替换为你真实的 TCGA/ROSMAP 数据读取代码（如 read.csv 或 readRDS）
# 确保：X 矩阵的行名为患者 ID（Sample Barcode），列名为基因/探针名。
set.seed(42)
num_train <- 600
num_test <- 275
total_genes <- 20531
total_probes <- 20100

# 模拟原始高维未清洗矩阵 (示例)
raw_mrna_train <- matrix(rnorm(num_train * total_genes, mean=5, sd=2), nrow=num_train)
rownames(raw_mrna_train) <- paste0("Train_Patient_", 1:num_train)
colnames(raw_mrna_train) <- paste0("Gene_", 1:total_genes)

raw_mrna_test  <- matrix(rnorm(num_test * total_genes, mean=5, sd=2), nrow=num_test)
rownames(raw_mrna_test) <- paste0("Test_Patient_", 1:num_test)
colnames(raw_mrna_test) <- paste0("Gene_", 1:total_genes)

raw_meth_train <- matrix(runif(num_train * total_probes, 0, 1), nrow=num_train)
rownames(raw_meth_train) <- paste0("Train_Patient_", 1:num_train)
colnames(raw_meth_train) <- paste0("Probe_", 1:total_probes)

raw_meth_test  <- matrix(runif(num_test * total_probes, 0, 1), nrow=num_test)
rownames(raw_meth_test) <- paste0("Test_Patient_", 1:num_test)
colnames(raw_meth_test) <- paste0("Probe_", 1:total_probes)

# 模拟临床分类标签 (如 BRCA 的 5 种亚型: 0, 1, 2, 3, 4)
y_train <- sample(0:4, num_train, replace=TRUE)
y_test  <- sample(0:4, num_test, replace=TRUE)


# ==============================================================================
# 3. 执行两阶段预处理管道 (Phase 1 & Phase 2)
# ==============================================================================

# 处理 mRNA 数据 (方差阈值 0.1, 目标维度 1000)
mrna_data <- preprocess_single_omics(
  X_train = raw_mrna_train, X_test = raw_mrna_test, y_train = y_train,
  variance_threshold = 0.1, top_k = 1000, omics_name = "BRCA_mRNA"
)

# 处理 甲基化 数据 (方差阈值 0.001, 目标维度 1000)
meth_data <- preprocess_single_omics(
  X_train = raw_meth_train, X_test = raw_meth_test, y_train = y_train,
  variance_threshold = 0.001, top_k = 1000, omics_name = "BRCA_Methylation"
)


# ==============================================================================
# 4. 规范化转换为 Data.Frame 并保存至 CSV
# ==============================================================================
# 确保创建保存目录
output_dir <- "./processed_data_for_python/"
if (!dir.exists(output_dir)) {
  dir.create(output_dir)
}

# 辅助保存函数：保留行名（样本ID），且明确列名
save_to_csv <- function(mat, file_path) {
  df <- as.data.frame(mat)
  # row.names = TRUE 会把患者 ID 作为第一列写出，Python 的 pandas 默认能无缝解析
  write.csv(df, file = file_path, row.names = TRUE, quote = FALSE)
  cat(sprintf("已成功导出: %s\n", file_path))
}

cat("\n--- 开始批量导出 CSV 文件 ---\n")

# 导出训练集与测试集的特征矩阵
save_to_csv(mrna_data$train, paste0(output_dir, "train_feat1_mrna.csv"))
save_to_csv(mrna_data$test,  paste0(output_dir, "test_feat1_mrna.csv"))

save_to_csv(meth_data$train, paste0(output_dir, "train_feat2_meth.csv"))
save_to_csv(meth_data$test,  paste0(output_dir, "test_feat2_meth.csv"))

# 导出对应的标签 (Labels)
# 标签直接拼上样本 ID 导出，确保 Python 端在构建图邻接矩阵时绝不会错位
df_y_train <- data.frame(Sample_ID = rownames(raw_mrna_train), Label = y_train)
df_y_test  <- data.frame(Sample_ID = rownames(raw_mrna_test),  Label = y_test)

write.csv(df_y_train, file = paste0(output_dir, "train_labels.csv"), row.names = FALSE, quote = FALSE)
write.csv(df_y_test,  file = paste0(output_dir, "test_labels.csv"),  row.names = FALSE, quote = FALSE)

cat("\n🎉 所有多组学预处理数据已成功对齐，并导出至 ./processed_data_for_python/ 文件夹！\n")
