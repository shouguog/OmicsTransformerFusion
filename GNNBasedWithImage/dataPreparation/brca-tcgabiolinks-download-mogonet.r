## ============================================================================
## brca-tcgabiolinks-download_mogonet.r
##
## Downloads TCGA-BRCA mRNA, DNA methylation, miRNA, and GISTIC2 CNV data via
## TCGAbiolinks, matches samples across all four omics types + PAM50 label,
## splits into train/test, and writes RAW (unfiltered, unscaled) matrices in
## the format mogonet_preprocess.py expects:
##
##   raw/mrna_train.csv,         raw/mrna_test.csv
##   raw/methylation_train.csv,  raw/methylation_test.csv
##   raw/mirna_train.csv,        raw/mirna_test.csv
##   raw/cnv_train.csv,          raw/cnv_test.csv
##   raw/labels_train.csv,       raw/labels_test.csv
##
## Each omics CSV has: samples as ROWS, features as COLUMNS, a header row
## of feature names, and a first column "sample_id" of patient barcodes --
## i.e. exactly the format load_omics_table(..., has_sample_id_column=True)
## in mogonet_preprocess.py expects. Each labels CSV has a single column
## named "label" of integer class labels, same row order as the
## corresponding omics files for that split.
##
## THIS SCRIPT DOES NOT FILTER, PRESELECT, OR SCALE FEATURES. All of that
## (variance filtering, ANOVA+PC1 feature selection, [0,1] scaling) is now
## done downstream by mogonet_preprocess.py, so the preprocessing math lives
## in exactly one place rather than being duplicated in R and Python. This
## script's job is strictly: download, parse, match samples across omics
## types + label, and split train/test.
## ============================================================================
## CAVEATS -- READ BEFORE RUNNING (same as the original BRCA download script)
## ============================================================================
## 1. Expect a multi-hour run and tens of GB of temporary download storage.
## 2. Sample matching requires ALL FOUR omics types + a PAM50 label; the
##    matched count is printed explicitly, with a warning if under 100.
## 3. PAM50 label string matching (label_map below) may need adjustment
##    depending on your installed TCGAbiolinks version's exact output
##    strings -- inspect the printed table(pam50_labels$pam50) if labels
##    look wrong or incomplete.
## 4. No preprocessing happens here -- raw log2/CPM-normalized mRNA and
##    miRNA, raw beta-values for methylation, and raw GISTIC2 calls for CNV
##    are written as-is (after sample matching/splitting only). Variance
##    filtering and feature selection are mogonet_preprocess.py's job.
## ============================================================================

required_pkgs <- c("TCGAbiolinks", "SummarizedExperiment", "caret")
missing_pkgs <- required_pkgs[!sapply(required_pkgs, requireNamespace, quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  stop(paste0(
    "Missing required packages: ", paste(missing_pkgs, collapse = ", "), ".\n",
    "Install via:\n",
    "  if (!require('BiocManager')) install.packages('BiocManager')\n",
    "  BiocManager::install(c('TCGAbiolinks', 'SummarizedExperiment'))\n",
    "  install.packages('caret')"
  ))
}

library(TCGAbiolinks)
library(SummarizedExperiment)
library(caret)
options(timeout = 1000)
set.seed(42)

out_dir <- "BRCAraw"
dir.create(out_dir, showWarnings = FALSE)

## ============================================================================
## STEP 1: Download each omics type
## ============================================================================

cat("\n=== Downloading mRNA expression (STAR - Counts) ===\n")
#query_mrna <- GDCquery(
#  project = "TCGA-BRCA",
#  data.category = "Transcriptome Profiling",
#  data.type = "Gene Expression Quantification",
#  workflow.type = "STAR - Counts"
#)
##GDCdownload(query_mrna)
#GDCdownload(query_mrna, method = "api", files.per.chunk = 50)
#mrna_se <- GDCprepare(query_mrna)
#save(mrna_se, file="brca_mrna_se.RData")
load("brca_mrna_se.RData")
cat("\n=== Downloading DNA methylation (Illumina Human Methylation 27) ===\n")
#query_meth <- GDCquery(
#  project = "TCGA-BRCA",
#  data.category = "DNA Methylation",
#  platform = "Illumina Human Methylation 450",
#  data.type = "Methylation Beta Value"
#)
#GDCdownload(query_meth)
#GDCdownload(query_meth, method = "api", files.per.chunk = 50)
#meth_se <- GDCprepare(query_meth)
#save(meth_se, file="brca_meth_se.RData")
load("brca_meth_se.RData")
cat("\n=== Downloading miRNA expression ===\n")
query_mirna <- GDCquery(
  project = "TCGA-BRCA",
  data.category = "Transcriptome Profiling",
  data.type = "miRNA Expression Quantification"
)
#GDCdownload(query_mirna)
GDCdownload(query_mirna, method = "api", files.per.chunk = 200)
mirna_data <- GDCprepare(query_mirna)

cat("\n=== Downloading CNV (GISTIC2 gene-level thresholded calls) ===\n")
query_cnv <- GDCquery(
  project = "TCGA-BRCA",
  data.category = "Copy Number Variation",
  workflow.type = "ASCAT3",  # <-- Add this line to isolate a single pipeline
  data.type = "Gene Level Copy Number",
  access = "open"
)
#GDCdownload(query_cnv)
GDCdownload(query_cnv, method = "api", files.per.chunk = 50)
cnv_se <- GDCprepare(query_cnv)
save(cnv_se, file="brca_cnv_se.RData")
## ============================================================================
## STEP 2: Download PAM50 subtype labels
## ============================================================================

cat("\n=== Fetching PAM50 subtype labels ===\n")
subtype_info <- TCGAquery_subtype(tumor = "BRCA")
pam50_col <- intersect(c("BRCA_Subtype_PAM50", "PAM50.mRNA"), colnames(subtype_info))
if (length(pam50_col) == 0) {
  stop("Could not find a PAM50 subtype column in TCGAquery_subtype() output. ",
       "Inspect colnames(subtype_info) manually and adjust pam50_col below.")
}
pam50_col <- pam50_col[1]

pam50_labels <- data.frame(
  patient_barcode = substr(subtype_info$patient, 1, 12),
  pam50 = subtype_info[[pam50_col]],
  stringsAsFactors = FALSE
)
pam50_labels <- pam50_labels[!is.na(pam50_labels$pam50) & pam50_labels$pam50 != "", ]

label_map <- c(
  "Normal-like" = 0, "Normal" = 0,
  "Basal-like" = 1, "Basal" = 1,
  "HER2-enriched" = 2, "Her2" = 2, "HER2" = 2,
  "Luminal A" = 3, "LumA" = 3,
  "Luminal B" = 4, "LumB" = 4
)
pam50_labels$label_int <- label_map[pam50_labels$pam50]
unmapped <- pam50_labels[is.na(pam50_labels$label_int), ]
if (nrow(unmapped) > 0) {
  cat("WARNING:", nrow(unmapped), "samples have an unrecognized PAM50 string: ",
      paste(unique(unmapped$pam50), collapse = ", "), "\n")
  cat("These will be dropped. Check label_map above if this count looks large.\n")
}
pam50_labels <- pam50_labels[!is.na(pam50_labels$label_int), ]
cat("PAM50 label counts:\n")
print(table(pam50_labels$pam50))

## ============================================================================
## STEP 3: Extract patient-level barcodes, primary tumor samples only
## ============================================================================

get_patient_barcode <- function(full_barcodes) substr(full_barcodes, 1, 12)
filter_primary_tumor <- function(full_barcodes) substr(full_barcodes, 14, 15) == "01"

## ---- mRNA ----
mrna_counts <- assay(mrna_se, "unstranded")
mrna_keep <- filter_primary_tumor(colnames(mrna_counts))
mrna_counts <- mrna_counts[, mrna_keep]
colnames(mrna_counts) <- get_patient_barcode(colnames(mrna_counts))
mrna_counts <- mrna_counts[, !duplicated(colnames(mrna_counts))]
lib_sizes <- colSums(mrna_counts)
mrna_cpm <- sweep(mrna_counts, 2, lib_sizes, FUN = "/") * 1e6
mrna_log <- log2(mrna_cpm + 1)
cat("mRNA matrix (genes x patients):", nrow(mrna_log), "x", ncol(mrna_log), "\n")

## ---- Methylation ----
meth_beta <- assay(meth_se)
meth_keep <- filter_primary_tumor(colnames(meth_beta))
meth_beta <- meth_beta[, meth_keep]
colnames(meth_beta) <- get_patient_barcode(colnames(meth_beta))
meth_beta <- meth_beta[, !duplicated(colnames(meth_beta))]
meth_beta <- meth_beta[complete.cases(meth_beta), ]
cat("Methylation matrix (probes x patients):", nrow(meth_beta), "x", ncol(meth_beta), "\n")

## ---- miRNA ----
mirna_rpm_cols <- grep("^reads_per_million_miRNA_mapped_", colnames(mirna_data), value = TRUE)
mirna_mat <- as.matrix(mirna_data[, mirna_rpm_cols])
rownames(mirna_mat) <- mirna_data$miRNA_ID
colnames(mirna_mat) <- sub("^reads_per_million_miRNA_mapped_", "", mirna_rpm_cols)
mirna_keep <- filter_primary_tumor(colnames(mirna_mat))
mirna_mat <- mirna_mat[, mirna_keep]
colnames(mirna_mat) <- get_patient_barcode(colnames(mirna_mat))
mirna_mat <- mirna_mat[, !duplicated(colnames(mirna_mat))]
mirna_log <- log2(mirna_mat + 1)
cat("miRNA matrix (miRNAs x patients):", nrow(mirna_log), "x", ncol(mirna_log), "\n")

## ---- CNV ----
cnv_mat <- assay(cnv_se)
cnv_keep <- filter_primary_tumor(colnames(cnv_mat))
cnv_mat <- cnv_mat[, cnv_keep]
colnames(cnv_mat) <- get_patient_barcode(colnames(cnv_mat))
cnv_mat <- cnv_mat[, !duplicated(colnames(cnv_mat))]
mode(cnv_mat) <- "numeric"
cat("CNV matrix (genes x patients):", nrow(cnv_mat), "x", ncol(cnv_mat), "\n")

## ============================================================================
## STEP 4: Match patients across ALL FOUR omics types + PAM50 label
## ============================================================================

common_patients <- Reduce(intersect, list(
  colnames(mrna_log), colnames(meth_beta), colnames(mirna_log),
  colnames(cnv_mat), pam50_labels$patient_barcode
))
cat("\n=== Sample matching ===\n")
cat("mRNA patients:", ncol(mrna_log), "\n")
cat("Methylation patients:", ncol(meth_beta), "\n")
cat("miRNA patients:", ncol(mirna_log), "\n")
cat("CNV patients:", ncol(cnv_mat), "\n")
cat("PAM50-labeled patients:", nrow(pam50_labels), "\n")
cat("Patients with all FOUR omics types + PAM50 label:", length(common_patients), "\n")
if (length(common_patients) < 100) {
  warning("Fewer than 100 matched patients remain -- check methylation ",
          "platform coverage (27k vs 450k) and CNV availability above.")
}

mrna_log   <- mrna_log[, common_patients]
meth_beta  <- meth_beta[, common_patients]
mirna_log  <- mirna_log[, common_patients]
cnv_mat    <- cnv_mat[, common_patients]
labels_df  <- pam50_labels[match(common_patients, pam50_labels$patient_barcode), ]
stopifnot(all(labels_df$patient_barcode == common_patients))

## ============================================================================
## STEP 5: Train/test split (70/30, stratified by PAM50 label)
## ============================================================================

train_idx <- createDataPartition(labels_df$label_int, p = 0.7, list = FALSE)
train_patients <- common_patients[train_idx]
test_patients  <- common_patients[-train_idx]
cat("\nTrain patients:", length(train_patients), " | Test patients:", length(test_patients), "\n")

## ============================================================================
## STEP 6: Write RAW matrices (samples x features, with sample_id column),
## in exactly the format mogonet_preprocess.py's load_omics_table() expects.
## NO filtering, preselection, or scaling happens here.
## ============================================================================

write_raw_omics_csv <- function(mat_features_by_samples, patients_subset, out_path) {
  ## mat_features_by_samples: features (rows) x patients (columns), as held
  ## in this script's R variables (mrna_log, meth_beta, etc.)
  ## Writes samples (rows) x features (columns) with a leading sample_id
  ## column, matching mogonet_preprocess.py's expected input shape.
  sub_mat <- mat_features_by_samples[, patients_subset, drop = FALSE]
  df_out <- as.data.frame(t(sub_mat))
  df_out <- cbind(sample_id = rownames(df_out), df_out)
  write.csv(df_out, out_path, row.names = FALSE)
}

write_raw_omics_csv(mrna_log,  train_patients, file.path(out_dir, "mrna_train.csv"))
write_raw_omics_csv(mrna_log,  test_patients,  file.path(out_dir, "mrna_test.csv"))

write_raw_omics_csv(meth_beta, train_patients, file.path(out_dir, "methylation_train.csv"))
write_raw_omics_csv(meth_beta, test_patients,  file.path(out_dir, "methylation_test.csv"))

write_raw_omics_csv(mirna_log, train_patients, file.path(out_dir, "mirna_train.csv"))
write_raw_omics_csv(mirna_log, test_patients,  file.path(out_dir, "mirna_test.csv"))

write_raw_omics_csv(cnv_mat,   train_patients, file.path(out_dir, "cnv_train.csv"))
write_raw_omics_csv(cnv_mat,   test_patients,  file.path(out_dir, "cnv_test.csv"))

## ---- Labels, one "label" column, matching row order of the omics files
## above for the same split (train patients were written in the order of
## train_patients; label rows below use the SAME order) ----
y_tr_df <- data.frame(sample_id = train_patients,
                       label = labels_df$label_int[match(train_patients, labels_df$patient_barcode)])
y_te_df <- data.frame(sample_id = test_patients,
                       label = labels_df$label_int[match(test_patients, labels_df$patient_barcode)])
write.csv(y_tr_df[, "label", drop = FALSE], file.path(out_dir, "labels_train.csv"), row.names = FALSE)
write.csv(y_te_df[, "label", drop = FALSE], file.path(out_dir, "labels_test.csv"), row.names = FALSE)

cat("\n=== DONE ===\n")
cat("Raw (unfiltered, unscaled) BRCA matrices written to:", normalizePath(out_dir), "\n")
cat("Train:", length(train_patients), "samples | Test:", length(test_patients), "samples\n")
cat("Label distribution (train):\n"); print(table(y_tr_df$label))
cat("Label distribution (test):\n"); print(table(y_te_df$label))
cat("\nNEXT STEP: run mogonet_preprocess.py, pointing its load_omics_table()\n")
cat("calls at the files in '", out_dir, "/' written by this script, with\n")
cat("out_dir='BRCA' to produce the final MOGONET-formatted 1_tr.csv etc.\n")
