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
# Strategy 1: Strictly remove probes with "all-sample missingness" or "high missing rates" (gene cleaning standard)
# ==============================================================================
# Calculate the NA proportion of each probe (each row) across all samples
probe_na_ratio <- rowMeans(is.na(meth_raw))

# Filtering criterion: Discard probes that are NA in more than 10% of samples (can be adjusted to 20% if needed)
# This directly removes probes with extremely poor sequencing quality
keep_probes <- which(probe_na_ratio <= 0.10)
meth_filtered <- meth_raw[keep_probes, , drop = FALSE]

cat(sprintf("Strategy 1 completed: Removed high missing-rate probes, remaining probes: %d\n", nrow(meth_filtered)))

# ==============================================================================
# Strategy 2: Perform "median/mean imputation" for a small number of sporadic NA values
# ==============================================================================
# If a few samples still have missing values at certain loci after filtering, they are typically imputed using the probe's median across other samples
# This is the most mainstream and efficient approach for deep learning multi-omics tasks
cat("Imputing remaining sporadic NA values with probe medians...\n")

for (i in 1:nrow(meth_filtered)) {
  if (any(is.na(meth_filtered[i, ]))) {
    # Calculate the median of non-NA samples for the current probe
    row_median <- median(meth_filtered[i, ], na.rm = TRUE)
    
    # If the entire row is NA (theoretically already excluded by Strategy 1), fill with 0; otherwise, fill with the median
    if (is.na(row_median)) {
      meth_filtered[i, is.na(meth_filtered[i, ])] <- 0
    } else {
      meth_filtered[i, is.na(meth_filtered[i, ])] <- row_median
    }
  }
}

# Final safety check: Ensure there are zero NAs left in the matrix
assert_no_na <- sum(is.na(meth_filtered)) == 0
cat(sprintf("Strategy 2 completed: Total remaining NAs = %d (Status: %s)\n", 
            sum(is.na(meth_filtered)), if(assert_no_na) "✅ Clean" else "❌ Residual NAs remain"))


# Method A (Most standard): Use mcols() to extract feature metadata
gene_mapping <- mcols(meth_se)$gene
# Method B (Shorthand): Apply the $ operator directly to rowRanges
gene_mapping <- rowRanges(meth_se)$gene

library(tidyverse)
# 1. Extract the clean, NA-free probe expression matrix (Samples x Probes)
# (Assuming you have already completed the NA filtering and imputation in the previous steps)
meth_clean_mat <- meth_filtered 
# 2. Extract the probe ID to gene name mapping table directly from the meth_se object
probe_to_gene_gdc <- data.frame(
  Probe = rownames(meth_se),
  Gene = mcols(meth_se)$gene  # Or $gene, modify according to your verification results
)

# 3. Filter out probes not mapped to any gene, and handle multi-gene mappings
probe_to_gene_gdc <- probe_to_gene_gdc %>%
  filter(!is.na(Gene) & Gene != "") %>%
  # If a probe maps to multiple genes (separated by semicolons), keep only the first gene
  mutate(Gene = sapply(strsplit(as.character(Gene), ";"), `[`, 1))

# 4. Merge and calculate gene-level average Beta values
meth_df <- as.data.frame(meth_clean_mat)
meth_df$Probe <- rownames(meth_clean_mat)

gene_level_meth <- meth_df %>%
  inner_join(probe_to_gene_gdc, by = "Probe") %>%
  select(-Probe) %>%
  group_by(Gene) %>%
  summarise(across(everything(), mean, na.rm = TRUE))

# Convert back to a matrix and transpose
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
