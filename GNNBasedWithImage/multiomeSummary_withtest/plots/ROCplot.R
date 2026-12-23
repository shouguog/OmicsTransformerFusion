rm(list = ls())
library(pROC)
top<-read.table("../LGG_top_rep.txt", header = TRUE)
for(ii in 1:12){
  filename<-paste0("../../", top$folder[ii], "/results_withTest/", top$filename[ii], "/rep_", top$rep[ii], "_")
  te_prob<-read.csv(paste0(filename, "te_prob.csv"), header = FALSE)
  labels<-read.csv(paste0(filename, "labels.csv"), header = FALSE)
  # actual: vector of true binary labels (e.g., 0/1 or factor)
  # pred_prob: numeric vector of predicted probabilities for the positive class
  roc_obj <- roc(labels$V1, te_prob$V1)
  # Plot with AUC displayed directly on the graph
  png(paste0(top$folder[ii], "_", top$filename[ii], "_", top$rep[ii], ".png"), width = 1000, height = 1000, res = 200)
  print(plot(roc_obj, print.auc = TRUE, col = "#1c61b6", lwd = 2))
  dev.off()
}


#Labels: Basal = 0, Her2 = 1, LumA = 2, LumB = 3
##The code to create dataset TranformerStudy/MOSTHREEGRAPHS/multiome/TCGAimage/TITAN/mogonetData
##The data is copied to ../../ for run
rm(list = ls())
library(yardstick)
library(ggplot2)
top<-read.table("../BRCA_top_rep.txt", header = TRUE)
for(ii in 1:12){
  filename<-paste0("../../", top$folder[ii], "/results_withTest/", top$filename[ii], "/rep_", top$rep[ii], "_")
  te_prob<-read.csv(paste0(filename, "te_prob.csv"), header = FALSE)
  colnames(te_prob)<-c("Basal","Her2","LumA", "LumB")
  labels<-read.csv(paste0(filename, "labels.csv"), header = FALSE)
  te_prob$label<-"NA"
  te_prob$label[labels$V1==0]<-"Basal"
  te_prob$label[labels$V1==1]<-"Her2"
  te_prob$label[labels$V1==2]<-"LumA"
  te_prob$label[labels$V1==3]<-"LumB"
  te_prob$label<-as.factor(te_prob$label)
  # Calculate One-vs-Rest ROC curves across all classes
  roc_data <- roc_curve(te_prob, truth = label, Basal:LumB)
  # Plot all curves automatically
  png(paste0(top$folder[ii], "_", top$filename[ii], "_", top$rep[ii], ".png"), width = 1000, height = 1000, res = 200)
  print(autoplot(roc_data))
  dev.off()
}
# Example data included in yardstick (4 classes: VF, F, M, L)
data(hpc_cv)
hpc_cv$pred<-NULL
# Calculate One-vs-Rest ROC curves across all classes
roc_data <- roc_curve(hpc_cv, truth = obs, VF:L)
# Plot all curves automatically
autoplot(roc_data)
dev.off()
