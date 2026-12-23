rm(list = ls())
library(TCGAbiolinks)
library(dplyr)
options(timeout = 1200)
# 1. Fetch metadata table
query.meta <- GDCquery(
  project = "TCGA-LGG",
  data.category = "Biospecimen",
  data.type = "Slide Image",
  experimental.strategy = "Diagnostic Slide"
)
metadata <- getResults(query.meta)

# 1. Your target short barcodes
#target_samples <- c("TCGA-EW-A6SA", "TCGA-B6-A1KF", "TCGA-A8-A090")
length(unique(metadata$cases))
#[1] 1062
target_samples <- unique(metadata$cases)
# 2. Pull down the full metadata skeleton
message("Querying TCGA-LGG metadata...")
wsi_query <- GDCquery(
  project = "TCGA-LGG",
  data.category = "Biospecimen",
  data.type = "Slide Image",
  experimental.strategy = "Diagnostic Slide"
)

# 3. Pull out the manifest matrix
full_manifest <- getResults(wsi_query)

# 4. Target your specific barcodes AND isolate DX1 slides
filtered_manifest <- full_manifest %>%
  filter(sapply(cases, function(x) any(sapply(target_samples, function(s) grepl(s, x))))) %>%
  filter(grepl("DX1", file_name, ignore.case = TRUE))

# --- THE FIX ---
# Manually subset the file metadata inside the query object using our DX1 subset
wsi_query$results[[1]] <- wsi_query$results[[1]] %>% 
  filter(id %in% filtered_manifest$id)
filtered_manifest<-filtered_manifest[, c("id", "file_name", "md5sum", "file_size", "state")]
colnames(filtered_manifest)<-c("id", "filename", "md5", "size", "state")
filtered_manifest$filename<-paste0(filtered_manifest$id, "/", filtered_manifest$filename)
write.table(filtered_manifest, file = "filtered_manifest_LGG.txt", quote = FALSE, row.names = FALSE, sep = "\t")
# 5. Double-check your final subset matches
print("Target files staged for download:")
print(wsi_query$results[[1]][, c("file_name", "file_size")])

# 6. Safely execute download with the modified query object
if(nrow(wsi_query$results[[1]]) > 0) {
  GDCdownload(
    query = wsi_query,
    method = "api",files.per.chunk = 1
  )
} else {
  stop("No matching DX1 slides found for the requested samples.")
}

