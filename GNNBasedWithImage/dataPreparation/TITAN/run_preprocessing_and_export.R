# ==============================================================================
# Main Dispatcher Script: Multi-omics preprocessing and exporting to CSV for Python Graph Network training
# ==============================================================================

# 1. Load core preprocessing functions (assuming you saved the functions from the previous step in preprocessing.R in the current directory)
#source("preprocessing.R")
library(matrixStats) # Used for efficient computation of row/column variances; if not installed, run install.packages("matrixStats")

preprocess_single_omics <- function(X_train, X_test, y_train, variance_threshold, top_k, omics_name = "Omics") {
  # Ensure inputs are in matrix format (samples x features)
  X_train <- as.matrix(X_train)
  X_test <- as.matrix(X_test)
  y_train <- as.factor(y_train) # Labels must be of Factor type for ANOVA
  
  cat(sprintf("\n--- Starting Omics Processing: %s ---\n", omics_name))
  cat(sprintf("Original training set dimensions: %d samples, %d features\n", nrow(X_train), ncol(X_train)))
  
  # ==========================================
  # Phase 1: Unsupervised Variance Filtering
  # ==========================================
  # Calculate the variance of each column (each feature) on the training set
  train_variances <- colVars(X_train)
  
  # Identify column indices where variance exceeds the threshold
  keep_indices <- which(train_variances > variance_threshold)
  
  if (length(keep_indices) == 0) {
    stop("Error: Variance threshold is too high, no features were retained!")
  }
  
  X_train_filtered <- X_train[, keep_indices, drop = FALSE]
  X_test_filtered <- X_test[, keep_indices, drop = FALSE]
  cat(sprintf("Features retained after Phase 1 (Variance Filtering > %g): %d\n", variance_threshold, ncol(X_train_filtered)))
  
  # If the number of remaining features is less than the target top_k, retain all of them
  actual_top_k <- min(top_k, ncol(X_train_filtered))
  if (actual_top_k < top_k) {
    warning(sprintf("Warning: Fewer than %d features remaining; all %d remaining features will be retained.", top_k, actual_top_k))
  }
  
  # ==========================================
  # Phase 2: Supervised ANOVA F-Value Selection
  # ==========================================
  cat("Computing ANOVA F-values...\n")
  
  # Vectorized function for fast computation of one-way ANOVA F-values (hundreds of times faster than loops)
  compute_anova_f <- function(mat, groups) {
    # Convert to factor and numeric
    g <- as.numeric(groups)
    k <- length(unique(g))
    n <- length(g)
    
    # Calculate grand mean and group means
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
    
    # Calculate Sum of Squares Between groups (SSB)
    ssb <- numeric(ncol(mat))
    for(i in 1:k) {
      ssb <- ssb + group_sizes[i] * (group_means[i, ] - grand_mean)^2
    }
    df_between <- k - 1
    msb <- ssb / df_between
    
    # Calculate Sum of Squares Within groups (SSW) and Total Sum of Squares (SST)
    # SST = colSums2((mat - grand_mean)^2)
    # We can quickly calculate SST via total variance
    sst <- colVars(mat) * (n - 1)
    ssw <- sst - ssb
    df_within <- n - k
    msw <- ssw / df_within
    
    # Calculate F-values, handling extreme noise features where the denominator is 0
    f_scores <- msb / msw
    f_scores[is.nan(f_scores) | is.infinite(f_scores)] <- 0
    return(f_scores)
  }
  
  # Compute F-values on the filtered training set
  f_scores <- compute_anova_f(X_train_filtered, y_train)
  
  # Sort by F-value in descending order and extract the top K features
  top_k_indices <- order(f_scores, decreasing = TRUE)[1:actual_top_k]
  
  X_train_selected <- X_train_filtered[, top_k_indices, drop = FALSE]
  X_test_selected <- X_test_filtered[, top_k_indices, drop = FALSE]
  cat(sprintf("Phase 2 (ANOVA Top-%d) feature extraction completed.\n", actual_top_k))
  
  # ==========================================
  # Redundancy Check: First Principal Component (PC1) Explained Variance Verification
  # ==========================================
  # Perform PCA only on the training set
  pca_res <- prcomp(X_train_selected, center = TRUE, scale. = FALSE)
  # Calculate explained variance ratio
  vars <- pca_res$sdev^2
  pc1_variance <- vars[1] / sum(vars)
  
  cat(sprintf("💡 Redundancy Verification: Explained variance ratio of PC1 for selected features: %.4f\n", pc1_variance))
  if (pc1_variance >= 0.50) {
    warning(sprintf("⚠️ Warning: PC1 explained variance >= 50%% (%.2f), selected features may have high redundancy!", pc1_variance))
  } else {
    cat("✅ Check Passed: PC1 explained variance < 50%, feature set exhibits diversity.\n")
  }
  
  # ==========================================
  # Linear Scaling: Normalize to [0, 1] space (MinMax Scaling)
  # ==========================================
  # Strictly use the min and max of the training set to scale both training and test sets
  train_mins <- colMins(X_train_selected)
  train_maxs <- colMaxs(X_train_selected)
  train_ranges <- train_maxs - train_mins
  
  # Avoid division by zero (if a feature has identical values across all samples)
  train_ranges[train_ranges == 0] <- 1
  
  # Normalize training set
  X_train_scaled <- t((t(X_train_selected) - train_mins) / train_ranges)
  # Normalize test set (using statistics from the training set)
  X_test_scaled <- t((t(X_test_selected) - train_mins) / train_ranges)
  
  # Return a List containing the processed data
  return(list(train = X_train_scaled, test = X_test_scaled))
}


# 2. [Simulate/Load your raw data] 
# Please replace the following section with your actual TCGA/ROSMAP data loading code (e.g., read.csv or readRDS)
# Ensure that: Row names of X matrices are patient IDs (Sample Barcodes), and column names are gene/probe names.
set.seed(42)
num_train <- 600
num_test <- 275
total_genes <- 20531
total_probes <- 20100

# Simulate raw high-dimensional uncleaned matrices (Example)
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

# Simulate clinical classification labels (e.g., 5 subtypes of BRCA: 0, 1, 2, 3, 4)
y_train <- sample(0:4, num_train, replace=TRUE)
y_test  <- sample(0:4, num_test, replace=TRUE)


# ==============================================================================
# 3. Execute Two-Phase Preprocessing Pipeline (Phase 1 & Phase 2)
# ==============================================================================

# Process mRNA data (variance threshold 0.1, target dimension 1000)
mrna_data <- preprocess_single_omics(
  X_train = raw_mrna_train, X_test = raw_mrna_test, y_train = y_train,
  variance_threshold = 0.1, top_k = 1000, omics_name = "BRCA_mRNA"
)

# Process Methylation data (variance threshold 0.001, target dimension 1000)
meth_data <- preprocess_single_omics(
  X_train = raw_meth_train, X_test = raw_meth_test, y_train = y_train,
  variance_threshold = 0.001, top_k = 1000, omics_name = "BRCA_Methylation"
)


# ==============================================================================
# 4. Standardize conversion to Data.Frame and save to CSV
# ==============================================================================
# Ensure the output directory is created
output_dir <- "./processed_data_for_python/"
if (!dir.exists(output_dir)) {
  dir.create(output_dir)
}

# Helper save function: retain row names (Sample IDs) and explicitly keep column names
save_to_csv <- function(mat, file_path) {
  df <- as.data.frame(mat)
  # row.names = TRUE writes patient IDs as the first column, which Python's pandas can seamlessly parse by default
  write.csv(df, file = file_path, row.names = TRUE, quote = FALSE)
  cat(sprintf("Successfully exported: %s\n", file_path))
}

cat("\n--- Starting batch export of CSV files ---\n")

# Export feature matrices for training and test sets
save_to_csv(mrna_data$train, paste0(output_dir, "train_feat1_mrna.csv"))
save_to_csv(mrna_data$test,  paste0(output_dir, "test_feat1_mrna.csv"))

save_to_csv(meth_data$train, paste0(output_dir, "train_feat2_meth.csv"))
save_to_csv(meth_data$test,  paste0(output_dir, "test_feat2_meth.csv"))

# Export corresponding labels
# Labels are exported directly paired with Sample IDs to ensure no misalignment when building graph adjacency matrices in Python
df_y_train <- data.frame(Sample_ID = rownames(raw_mrna_train), Label = y_train)
df_y_test  <- data.frame(Sample_ID = rownames(raw_mrna_test),  Label = y_test)

write.csv(df_y_train, file = paste0(output_dir, "train_labels.csv"), row.names = FALSE, quote = FALSE)
write.csv(df_y_test,  file = paste0(output_dir, "test_labels.csv"),  row.names = FALSE, quote = FALSE)

cat("\n🎉 All preprocessed multi-omics data have been successfully aligned and exported to the ./processed_data_for_python/ folder!\n")
