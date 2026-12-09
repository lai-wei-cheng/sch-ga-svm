# Local Sensitivity Check: Impact of Removing IAC Outliers (z < -3 and z < -2)
# on Discovery Cohort Differential Expression & Top-150 Gene Pool

out_dir <- "C:/Users/laiweicheng/.gemini/antigravity/scratch/personal-hub/schizophrenia-ga-svm/analysis/output_v4"

e17 <- as.matrix(read.csv(file.path(out_dir, "clean_expr_GSE17612.csv"), row.names = 1, check.names = FALSE))
p17 <- read.csv(file.path(out_dir, "phenotype_clean_GSE17612.csv"), row.names = 1, check.names = FALSE)
e53 <- as.matrix(read.csv(file.path(out_dir, "clean_expr_GSE53987.csv"), row.names = 1, check.names = FALSE))
p53 <- read.csv(file.path(out_dir, "phenotype_clean_GSE53987.csv"), row.names = 1, check.names = FALSE)
iac <- read.csv(file.path(out_dir, "qc_iac_outliers_v4.csv"), stringsAsFactors = FALSE)

common_g <- intersect(rownames(e17), rownames(e53))
e17 <- e17[common_g, rownames(p17), drop = FALSE]
e53 <- e53[common_g, rownames(p53), drop = FALSE]

fit_ols_t <- function(expr_mat, ph_df, keep_gsms) {
  m <- expr_mat[, keep_gsms, drop = FALSE]
  ph <- ph_df[keep_gsms, , drop = FALSE]
  covs <- intersect(c("age", "sex", "pH", "PMI"), colnames(ph))
  for (cc in covs) ph[[cc]] <- as.numeric(scale(as.numeric(ph[[cc]])))
  ph$diagnosis <- as.numeric(ph$diagnosis)
  des <- model.matrix(as.formula(paste("~", paste(c("diagnosis", covs), collapse = " + "))), data = ph)
  qr_d <- qr(des)
  # Vectorized OLS across all genes
  coef_mat <- qr.coef(qr_d, t(m))
  resid_mat <- t(m) - des %*% coef_mat
  df_res <- nrow(des) - ncol(des)
  sigma2 <- colSums(resid_mat^2) / df_res
  se_diag <- sqrt(sigma2 * chol2inv(qr_d$qr)[2, 2])
  t_val <- coef_mat["diagnosis", ] / se_diag
  t_val[is.na(t_val)] <- 0
  return(t_val)
}

run_dual_meta <- function(keep17, keep53) {
  t17 <- fit_ols_t(e17, p17, keep17)
  t53 <- fit_ols_t(e53, p53, keep53)
  z_meta <- (sqrt(length(keep17)) * t17 + sqrt(length(keep53)) * t53) / sqrt(length(keep17) + length(keep53))
  conc <- (sign(t17) == sign(t53)) & (t17 != 0) & (t53 != 0)
  ord <- order(!conc, -abs(z_meta))
  list(t17 = t17, t53 = t53, z = z_meta, conc = conc, top150 = common_g[ord[1:150]])
}

keep17_all <- rownames(p17)
keep53_all <- rownames(p53)
keep17_z3 <- setdiff(keep17_all, iac$gsm[iac$cohort == "GSE17612" & iac$outlier_z_lt_neg3])
keep53_z3 <- setdiff(keep53_all, iac$gsm[iac$cohort == "GSE53987" & iac$outlier_z_lt_neg3])
keep17_z2 <- setdiff(keep17_all, iac$gsm[iac$cohort == "GSE17612" & iac$outlier_z_lt_neg2])
keep53_z2 <- setdiff(keep53_all, iac$gsm[iac$cohort == "GSE53987" & iac$outlier_z_lt_neg2])

res_all <- run_dual_meta(keep17_all, keep53_all)
res_z3  <- run_dual_meta(keep17_z3, keep53_z3)
res_z2  <- run_dual_meta(keep17_z2, keep53_z2)

fm4d <- read.csv(file.path(out_dir, "final_model_4D_Dual_Clean_Gene.csv"), stringsAsFactors = FALSE)
genes4d <- unique(fm4d$feature)

cat(sprintf("Baseline (n17=%d, n53=%d): concordant=%d\n",
            length(keep17_all), length(keep53_all), sum(res_all$conc)))
cat(sprintf("Drop z<-3 (n17=%d, n53=%d): concordant=%d | cor(z)=%.4f | top150_overlap=%d/150 | 4D_genes_still_top150=%d/%d\n",
            length(keep17_z3), length(keep53_z3), sum(res_z3$conc),
            cor(res_all$z, res_z3$z), length(intersect(res_all$top150, res_z3$top150)),
            sum(genes4d %in% res_z3$top150), length(genes4d)))
cat(sprintf("Drop z<-2 (n17=%d, n53=%d): concordant=%d | cor(z)=%.4f | top150_overlap=%d/150 | 4D_genes_still_top150=%d/%d\n",
            length(keep17_z2), length(keep53_z2), sum(res_z2$conc),
            cor(res_all$z, res_z2$z), length(intersect(res_all$top150, res_z2$top150)),
            sum(genes4d %in% res_z2$top150), length(genes4d)))

sens_df <- data.frame(
  gene = genes4d,
  z_all = round(res_all$z[genes4d], 4),
  z_drop_z3 = round(res_z3$z[genes4d], 4),
  z_drop_z2 = round(res_z2$z[genes4d], 4),
  in_top150_drop_z3 = genes4d %in% res_z3$top150,
  in_top150_drop_z2 = genes4d %in% res_z2$top150
)
write.csv(sens_df, file.path(out_dir, "qc_iac_sensitivity_4D_v4.csv"), row.names = FALSE)
cat("IAC_SENSITIVITY_DONE\n")
