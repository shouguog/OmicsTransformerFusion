## ============================================================================
## lgg-tcgabiolinks-download_mogonet.r
##
## Downloads TCGA-LGG mRNA, DNA methylation, miRNA, and GISTIC2 CNV data via
## TCGAbiolinks, matches samples across all four omics types + tumor grade
## label, splits into train/test, and writes RAW (unfiltered, unscaled)
## matrices in the format mogonet_preprocess.py expects:
##
##   raw/mrna_train.csv,         raw/mrna_test.csv
##   raw/methylation_train.csv,  raw/methylation_test.csv
##   raw/mirna_train.csv,        raw/mirna_test.csv
##   raw/cnv_train.csv,          raw/cnv_test.csv
##   raw/labels_train.csv,       raw/labels_test.csv
##
## THIS SCRIPT DOES NOT FILTER, PRESELECT, OR SCALE FEATURES -- see the
## identical note in brca-tcgabiolinks-download_mogonet.r. All preprocessing
## math now lives in mogonet_preprocess.py only.
## ============================================================================
## CAVEATS -- same as the original LGG download script:
##   1. Multi-hour run, tens of GB temporary storage.
##   2. Grade label column name has varied across TCGA clinical data
##      releases -- this script checks known candidates and prints the full
##      column list + stops if none match, rather than guessing wrong.
##   3. Sample matching requires ALL FOUR omics types + G2/G3 grade; the
##      matched count is printed, with a warning if under 100.
## ============================================================================
rm(list = ls())
#required_pkgs <- c("TCGAbiolinks", "SummarizedExperiment", "caret")
#missing_pkgs <- required_pkgs[!sapply(required_pkgs, requireNamespace, quietly = TRUE)]
#if (length(missing_pkgs) > 0) {
#  stop(paste0(
#    "Missing required packages: ", paste(missing_pkgs, collapse = ", "), ".\n",
#    "Install via:\n",
#    "  if (!require('BiocManager')) install.packages('BiocManager')\n",
#    "  BiocManager::install(c('TCGAbiolinks', 'SummarizedExperiment'))\n",
#    "  install.packages('caret')"
#  ))
#}

library(TCGAbiolinks)
library(SummarizedExperiment)
library(caret)

set.seed(42)
options(timeout = 1000)
out_dir <- "LGGraw"
dir.create(out_dir, showWarnings = FALSE)

## ============================================================================
## STEP 1: Download each omics type
## ============================================================================

cat("\n=== Downloading mRNA expression (STAR - Counts) ===\n")
query_mrna <- GDCquery(
  project = "TCGA-LGG",
  data.category = "Transcriptome Profiling",
  data.type = "Gene Expression Quantification",
  workflow.type = "STAR - Counts"
)
#GDCdownload(query_mrna, method = "client")
GDCdownload(query_mrna, method = "api", files.per.chunk = 50)
mrna_se <- GDCprepare(query_mrna)
save(mrna_se, file="lgg_mrna_se.RData")
cat("\n=== Downloading DNA methylation (Illumina Human Methylation 27) ===\n")
query_meth <- GDCquery(
  project = "TCGA-LGG",
  data.category = "DNA Methylation",
  platform = "Illumina Human Methylation 450",
  data.type = "Methylation Beta Value"
)
#GDCdownload(query_meth, method = "client")
GDCdownload(query_meth, method = "api", files.per.chunk = 50)
meth_se <- GDCprepare(query_meth)
save(meth_se, file="lgg_meth_se.RData")
cat("\n=== Downloading miRNA expression ===\n")
query_mirna <- GDCquery(
  project = "TCGA-LGG",
  data.category = "Transcriptome Profiling",
  data.type = "miRNA Expression Quantification"
)
#GDCdownload(query_mirna, method = "client")
GDCdownload(query_mirna, method = "api", files.per.chunk = 100)
mirna_data <- GDCprepare(query_mirna)
save(mirna_data, file="lgg_mirna_se.RData")
cat("\n=== Downloading CNV (GISTIC2 gene-level thresholded calls) ===\n")
query_cnv <- GDCquery(
  project = "TCGA-LGG",
  data.category = "Copy Number Variation",
  data.type = "Gene Level Copy Number",
  workflow.type = "ASCAT3",  # <-- Add this line to isolate a single pipeline
  access = "open"
)
#GDCdownload(query_cnv, method = "client")
GDCdownload(query_cnv, method = "api", files.per.chunk = 50)
cnv_se <- GDCprepare(query_cnv)
save(cnv_se, file="lgg_cnv_se.RData")
## ============================================================================
## STEP 2: Download clinical data and extract tumor grade
## ============================================================================

cat("\n=== Fetching clinical data for tumor grade ===\n")
clinical <- GDCquery_clinic(project = "TCGA-LGG", type = "clinical")

grade_col_candidates <- c("neoplasm_histologic_grade", "tumor_grade", "grade")
grade_col <- intersect(grade_col_candidates, colnames(clinical))
if (length(grade_col) == 0) {
  cat("WARNING: none of the expected grade column names were found.\n")
  cat("Available clinical columns are:\n")
  print(colnames(clinical))
  stop("Inspect the column list above, set grade_col manually, and rerun.")
}
grade_col <- grade_col[1]
cat("Using clinical column:", grade_col, "\n")

grade_labels <- data.frame(
  patient_barcode = clinical$submitter_id,
  grade_raw = clinical[[grade_col]],
  stringsAsFactors = FALSE
)
cat("Raw grade value counts:\n")
print(table(grade_labels$grade_raw, useNA = "ifany"))

grade_map <- c("G2" = 0, "Grade II" = 0, "GRADE II" = 0,
               "G3" = 1, "Grade III" = 1, "GRADE III" = 1)
grade_labels$label_int <- grade_map[grade_labels$grade_raw]
n_dropped <- sum(is.na(grade_labels$label_int))
cat(n_dropped, "patients dropped due to non-G2/G3 grade\n")
grade_labels <- grade_labels[!is.na(grade_labels$label_int), ]
cat("Final grade label counts (0=G2, 1=G3):\n")
print(table(grade_labels$label_int))

## ============================================================================
## STEP 3: Extract patient-level barcodes, primary tumor samples only
## ============================================================================

get_patient_barcode <- function(full_barcodes) substr(full_barcodes, 1, 12)
filter_primary_tumor <- function(full_barcodes) substr(full_barcodes, 14, 15) == "01"

mrna_counts <- assay(mrna_se, "unstranded")
mrna_keep <- filter_primary_tumor(colnames(mrna_counts))
mrna_counts <- mrna_counts[, mrna_keep]
colnames(mrna_counts) <- get_patient_barcode(colnames(mrna_counts))
mrna_counts <- mrna_counts[, !duplicated(colnames(mrna_counts))]
lib_sizes <- colSums(mrna_counts)
mrna_cpm <- sweep(mrna_counts, 2, lib_sizes, FUN = "/") * 1e6
mrna_log <- log2(mrna_cpm + 1)
cat("mRNA matrix (genes x patients):", nrow(mrna_log), "x", ncol(mrna_log), "\n")

meth_beta <- assay(meth_se)
meth_keep <- filter_primary_tumor(colnames(meth_beta))
meth_beta <- meth_beta[, meth_keep]
colnames(meth_beta) <- get_patient_barcode(colnames(meth_beta))
meth_beta <- meth_beta[, !duplicated(colnames(meth_beta))]
meth_beta <- meth_beta[complete.cases(meth_beta), ]
cat("Methylation matrix (probes x patients):", nrow(meth_beta), "x", ncol(meth_beta), "\n")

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

cnv_mat <- assay(cnv_se)
cnv_keep <- filter_primary_tumor(colnames(cnv_mat))
cnv_mat <- cnv_mat[, cnv_keep]
colnames(cnv_mat) <- get_patient_barcode(colnames(cnv_mat))
cnv_mat <- cnv_mat[, !duplicated(colnames(cnv_mat))]
mode(cnv_mat) <- "numeric"
cat("CNV matrix (genes x patients):", nrow(cnv_mat), "x", ncol(cnv_mat), "\n")

## ============================================================================
## STEP 4: Match patients across mRNA, methylation, miRNA, CNV, and grade label
## ============================================================================

common_patients <- Reduce(intersect, list(
  colnames(mrna_log), colnames(meth_beta), colnames(mirna_log),
  colnames(cnv_mat), grade_labels$patient_barcode
))
cat("\n=== Sample matching ===\n")
cat("mRNA patients:", ncol(mrna_log), "\n")
cat("Methylation patients:", ncol(meth_beta), "\n")
cat("miRNA patients:", ncol(mirna_log), "\n")
cat("CNV patients:", ncol(cnv_mat), "\n")
cat("Grade-labeled (G2/G3) patients:", nrow(grade_labels), "\n")
cat("Patients with all FOUR omics types + grade label:", length(common_patients), "\n")
if (length(common_patients) < 100) {
  warning("Fewer than 100 matched patients remain.")
}

mrna_log  <- mrna_log[, common_patients]
meth_beta <- meth_beta[, common_patients]
mirna_log <- mirna_log[, common_patients]
cnv_mat   <- cnv_mat[, common_patients]
labels_df <- grade_labels[match(common_patients, grade_labels$patient_barcode), ]
stopifnot(all(labels_df$patient_barcode == common_patients))

## ============================================================================
## STEP 5: Train/test split (70/30, stratified)
## ============================================================================

train_idx <- createDataPartition(labels_df$label_int, p = 0.7, list = FALSE)
train_patients <- common_patients[train_idx]
test_patients  <- common_patients[-train_idx]
cat("\nTrain patients:", length(train_patients), " | Test patients:", length(test_patients), "\n")

## ============================================================================
## STEP 6: Write RAW matrices in mogonet_preprocess.py's expected format
## ============================================================================

write_raw_omics_csv <- function(mat_features_by_samples, patients_subset, out_path) {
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

y_tr_df <- data.frame(sample_id = train_patients,
                       label = labels_df$label_int[match(train_patients, labels_df$patient_barcode)])
y_te_df <- data.frame(sample_id = test_patients,
                       label = labels_df$label_int[match(test_patients, labels_df$patient_barcode)])
write.csv(y_tr_df[, "label", drop = FALSE], file.path(out_dir, "labels_train.csv"), row.names = FALSE)
write.csv(y_te_df[, "label", drop = FALSE], file.path(out_dir, "labels_test.csv"), row.names = FALSE)

cat("\n=== DONE ===\n")
cat("Raw (unfiltered, unscaled) LGG matrices written to:", normalizePath(out_dir), "\n")
cat("Train:", length(train_patients), "samples | Test:", length(test_patients), "samples\n")
cat("Label distribution (train, 0=G2/1=G3):\n"); print(table(y_tr_df$label))
cat("Label distribution (test, 0=G2/1=G3):\n"); print(table(y_te_df$label))
cat("\nNEXT STEP: run mogonet_preprocess.py with out_dir='LGG', pointing its\n")
cat("load_omics_table() calls at the files in '", out_dir, "/' written here.\n")
