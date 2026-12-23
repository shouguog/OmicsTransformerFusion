rm(list = ls())
sample<-"lgg"#"brca"
library(SummarizedExperiment)
##mRNA
load(paste0("../../TCGADataset/", sample, "_mrna_se.RData"))
count<-mrna_se@assays@data$unstranded
fpkm<-mrna_se@assays@data$fpkm_unstrand
# 1. Get all cell/sample names as a character vector
colnames(count)<-colnames(mrna_se)
colnames(fpkm)<-colnames(mrna_se)
# If there is a column named "gene_name" or "symbol"
rownames(count)<-rowRanges(mrna_se)$gene_name
rownames(fpkm)<-rowRanges(mrna_se)$gene_name
#colnames(count)[grepl("TCGA-GI-A2C8",colnames(count))]
#colnames(count)[grepl("-01",colnames(count))]
###Keep PT with only one sample
forFilitering<-data.frame(sample=colnames(count), pt=substr(colnames(count), 1,12))
forFilitering<-forFilitering[forFilitering$pt %in% names(table(forFilitering$pt))[table(forFilitering$pt)==1],]
count<-count[,forFilitering$sample]
fpkm<-fpkm[,forFilitering$sample]
###End Filtering
colnames(count)<-substr(colnames(count), 1,12)
colnames(fpkm)<-substr(colnames(fpkm), 1,12)

##miRNA.  #need to copy and change the name of brca_mirna_data.RData to brca_mirna_se.RData
load(paste0("../../TCGADataset/", sample, "_mirna_se.RData"))
rownames(mirna_data) <- mirna_data$miRNA_ID
mirna_data$miRNA_ID<-NULL
mirna_data<-mirna_data[, grepl("million", colnames(mirna_data))]
###Keep PT with only one sample
forFilitering<-data.frame(sample=colnames(mirna_data), pt=substr(colnames(mirna_data), 32,43))
forFilitering<-forFilitering[forFilitering$pt %in% names(table(forFilitering$pt))[table(forFilitering$pt)==1],]
mirna_data<-mirna_data[,forFilitering$sample]
###End Filtering
colnames(mirna_data)<-substr(colnames(mirna_data), 32,43)

##CNV
load(paste0("../../TCGADataset/", sample, "_cnv_se.RData"))
cnvcount<-cnv_se@assays@data$copy_number
rownames(cnvcount)<-cnv_se@rowRanges$gene_name
###Keep PT with only one sample
forFilitering<-data.frame(sample=colnames(cnvcount), pt=substr(colnames(cnvcount), 1,12))
forFilitering<-forFilitering[forFilitering$pt %in% names(table(forFilitering$pt))[table(forFilitering$pt)==1],]
cnvcount<-cnvcount[,forFilitering$sample]
###End Filtering
colnames(cnvcount)<-substr(colnames(cnvcount), 1,12)

##methylation
library(SummarizedExperiment)
load(paste0("../../TCGADataset/", sample, "_meth_se.RData"))
library(matrixStats)
meth_raw <- assay(meth_se)

# ==============================================================================
# 策略 1：严格去除“全样本缺失”或“高比例缺失”的探针（基因清洗标准）
# ==============================================================================
# 计算每个探针（每行）在所有样本中的 NA 比例
probe_na_ratio <- rowMeans(is.na(meth_raw))

# 过滤标准：丢弃在超过 10% 的样本中都是 NA 的探针（可根据需要调整为 20%）
# 这能直接剔除掉测序质量极差的探针
keep_probes <- which(probe_na_ratio <= 0.10)
meth_filtered <- meth_raw[keep_probes, , drop = FALSE]

cat(sprintf("策略 1 完成：移除了高缺失率探针，剩余探针数: %d\n", nrow(meth_filtered)))

# ==============================================================================
# 策略 2：对少量的零星 NA 值进行“中位数/均值填充” (Imputation)
# ==============================================================================
# 如果过滤后仍有少量样本在某些位点缺失，通常使用该探针在其他样本中的中位数填充
# 这是深度学习多组学任务最主流、效率最高的处理方式
cat("正在对剩余的零星 NA 值进行探针中位数填充...\n")

for (i in 1:nrow(meth_filtered)) {
  if (any(is.na(meth_filtered[i, ]))) {
    # 计算当前探针非 NA 样本的中位数
    row_median <- median(meth_filtered[i, ], na.rm = TRUE)
    
    # 如果整行都是 NA (理论上策略1已排除)，则填0；否则填中位数
    if (is.na(row_median)) {
      meth_filtered[i, is.na(meth_filtered[i, ])] <- 0
    } else {
      meth_filtered[i, is.na(meth_filtered[i, ])] <- row_median
    }
  }
}

# 终极安全检查：确保矩阵里一个 NA 都没有了
assert_no_na <- sum(is.na(meth_filtered)) == 0
cat(sprintf("策略 2 完成：NA 剩余总数 = %d (状态: %s)\n", 
            sum(is.na(meth_filtered)), if(assert_no_na) "✅ 干净" else "❌ 仍有残留"))


# 方式 A（最标准）：使用 mcols() 提取特征元数据
gene_mapping <- mcols(meth_se)$gene
# 方式 B（简写）：直接对 rowRanges 作用 $ 符号
gene_mapping <- rowRanges(meth_se)$gene

library(tidyverse)
# 1. 提取干净的无 NA 探针表达矩阵 (Samples x Probes)
# (假设你已经完成了前面步骤中的 NA 过滤与填充)
meth_clean_mat <- meth_filtered 
# 2. 直接从 meth_se 对象中提取探针 ID 到 基因名的映射表
probe_to_gene_gdc <- data.frame(
  Probe = rownames(meth_se),
  Gene = mcols(meth_se)$gene  # 或者 $gene，根据你的验证结果改写
)

# 3. 过滤掉未匹配到基因的探针，并处理多基因映射
probe_to_gene_gdc <- probe_to_gene_gdc %>%
  filter(!is.na(Gene) & Gene != "") %>%
  # 如果有些探针映射了多个基因（用分号隔开），只取第一个基因
  mutate(Gene = sapply(strsplit(as.character(Gene), ";"), `[`, 1))

# 4. 合并并计算基因级平均 Beta 值
meth_df <- as.data.frame(meth_clean_mat)
meth_df$Probe <- rownames(meth_clean_mat)

gene_level_meth <- meth_df %>%
  inner_join(probe_to_gene_gdc, by = "Probe") %>%
  select(-Probe) %>%
  group_by(Gene) %>%
  summarise(across(everything(), mean, na.rm = TRUE))

# 转换回矩阵并转置
gene_level_matrix <- as.matrix(gene_level_meth[-1])
rownames(gene_level_matrix) <- gene_level_meth$Gene
X_meth_final <- gene_level_matrix # Shouguo t(gene_level_matrix)
###Keep PT with only one sample
forFilitering<-data.frame(sample=colnames(X_meth_final), pt=substr(colnames(X_meth_final), 1,12))
forFilitering<-forFilitering[forFilitering$pt %in% names(table(forFilitering$pt))[table(forFilitering$pt)==1],]
X_meth_final<-X_meth_final[,forFilitering$sample]
colnames(X_meth_final)<-substr(colnames(X_meth_final), 1,12)

dim(X_meth_final)
dim(count)
dim(fpkm)

library(TCGAbiolinks)
library(dplyr)
# Retrieve the curated molecular subtype table for LGG
subtypes <- TCGAquery_subtype(tumor = sample)
rownames(subtypes)<-subtypes$patient
PTS<-intersect(colnames(fpkm), intersect(colnames(mirna_data), colnames(X_meth_final)))
#intersect(colnames(fpkm), intersect(colnames(cnvcount), colnames(X_meth_final)))
length(intersect(PTS, subtypes$patient)) #656
write.csv(fpkm, file=paste0("genomic/",sample, "_fpkm_mrna_se.csv"), quote = FALSE)
write.csv(cnvcount, file=paste0("genomic/",sample, "_cnvcount_se.csv"), quote = FALSE)
write.csv(mirna_data, file=paste0("genomic/",sample, "_mirna_se.csv"), quote = FALSE)
write.csv(X_meth_final, file=paste0("genomic/",sample, "_X_meth_final.csv"), quote = FALSE)
write.csv(subtypes, file=paste0("genomic/",sample, "_subtypes.csv"), quote = FALSE)
save(X_meth_final, fpkm, cnvcount, mirna_data, subtypes, file = paste0("genomic/", sample, "_fkpm_mirna_cnv_X_meth_final_subtypes.RData"))

