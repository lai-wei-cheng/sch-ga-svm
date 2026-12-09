args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript limma_ipw_v4.R <single|dual> ...")
}
mode <- args[1]

suppressPackageStartupMessages({
  library(limma)
})

run_limma_cohort <- function(expr_mat, pheno_df, sub_gsms, w_vec, fk_label) {
  expr_tr <- expr_mat[, sub_gsms, drop = FALSE]
  ph_tr <- pheno_df[sub_gsms, , drop = FALSE]
  cov_candidates <- c("age", "sex", "pH", "PMI")
  active_covs <- c()
  for (cc in cov_candidates) {
    if (cc %in% colnames(ph_tr)) {
      vals <- suppressWarnings(as.numeric(ph_tr[[cc]]))
      if (sum(!is.na(vals)) == nrow(ph_tr) && length(unique(vals)) > 1 && sd(vals) > 1e-8) {
        ph_tr[[cc]] <- (vals - mean(vals)) / sd(vals)
        active_covs <- c(active_covs, cc)
      }
    }
  }
  ph_tr$diagnosis <- as.numeric(ph_tr$diagnosis)
  rhs <- paste(c("diagnosis", active_covs), collapse = " + ")
  design <- model.matrix(as.formula(paste("~", rhs)), data = ph_tr)
  if (qr(design)$rank < ncol(design) || nrow(design) <= ncol(design) + 2) {
    design <- model.matrix(~ diagnosis, data = ph_tr)
  }

  w_mat <- matrix(rep(w_vec, each = nrow(expr_tr)), nrow = nrow(expr_tr), ncol = ncol(expr_tr))
  fit <- lmFit(expr_tr, design, weights = w_mat)
  fit <- tryCatch(
    eBayes(fit, trend = TRUE, robust = TRUE),
    error = function(e) eBayes(fit, trend = TRUE, robust = FALSE)
  )

  if (fk_label != "") {
    cat(sprintf(
      "LIMMA_IPW_%s active_covs=[%s] df.prior_mean=%.4f s2.prior_mean=%.6f\n",
      fk_label, paste(active_covs, collapse = ","), mean(fit$df.prior), mean(fit$s2.prior)
    ))
  }

  mod_t <- as.numeric(fit$t[, "diagnosis"])
  mod_t[is.na(mod_t)] <- 0.0
  names(mod_t) <- rownames(expr_tr)
  return(mod_t)
}

if (mode == "single") {
  if (length(args) < 6) stop("single mode needs 6 args")
  expr_csv <- args[2]
  pheno_csv <- args[3]
  splits_csv <- args[4]
  K <- as.integer(args[5])
  out_csv <- args[6]

  expr_all <- as.matrix(read.csv(expr_csv, row.names = 1, check.names = FALSE))
  pheno <- read.csv(pheno_csv, row.names = 1, check.names = FALSE)
  splits <- read.csv(splits_csv, stringsAsFactors = FALSE)

  fold_keys <- unique(splits$fold_key)
  out_list <- vector("list", length(fold_keys))

  for (i in seq_along(fold_keys)) {
    fk <- fold_keys[i]
    sub <- splits[splits$fold_key == fk, , drop = FALSE]
    fk_lbl <- if (i == 1 || fk == "FULL") fk else ""
    mod_t <- run_limma_cohort(expr_all, pheno, sub$gsm, as.numeric(sub$ipw_weight), fk_lbl)
    ord <- order(abs(mod_t), decreasing = TRUE)[1:min(K, length(mod_t))]
    out_list[[i]] <- data.frame(
      fold_key = fk,
      rank = seq_along(ord),
      gene = names(mod_t)[ord],
      stat = as.numeric(mod_t[ord]),
      concordant = TRUE,
      stringsAsFactors = FALSE
    )
  }
  res_df <- do.call(rbind, out_list)
  write.csv(res_df, out_csv, row.names = FALSE, quote = FALSE)
  cat(sprintf("LIMMA_IPW_SINGLE_DONE folds=%d rows=%d\n", length(fold_keys), nrow(res_df)))

} else if (mode == "dual") {
  if (length(args) < 8) stop("dual mode needs 8 args")
  expr17_csv <- args[2]
  pheno17_csv <- args[3]
  expr53_csv <- args[4]
  pheno53_csv <- args[5]
  splits_csv <- args[6]
  K <- as.integer(args[7])
  out_csv <- args[8]

  expr17 <- as.matrix(read.csv(expr17_csv, row.names = 1, check.names = FALSE))
  pheno17 <- read.csv(pheno17_csv, row.names = 1, check.names = FALSE)
  expr53 <- as.matrix(read.csv(expr53_csv, row.names = 1, check.names = FALSE))
  pheno53 <- read.csv(pheno53_csv, row.names = 1, check.names = FALSE)
  splits <- read.csv(splits_csv, stringsAsFactors = FALSE)

  common_g <- intersect(rownames(expr17), rownames(expr53))
  expr17 <- expr17[common_g, , drop = FALSE]
  expr53 <- expr53[common_g, , drop = FALSE]

  fold_keys <- unique(splits$fold_key)
  out_list <- vector("list", length(fold_keys))

  for (i in seq_along(fold_keys)) {
    fk <- fold_keys[i]
    sub17 <- splits[splits$fold_key == fk & splits$cohort == "GSE17612", , drop = FALSE]
    sub53 <- splits[splits$fold_key == fk & splits$cohort == "GSE53987", , drop = FALSE]
    fk_lbl17 <- if (i == 1 || fk == "FULL") paste0(fk, "_17") else ""
    fk_lbl53 <- if (i == 1 || fk == "FULL") paste0(fk, "_53") else ""

    t17 <- run_limma_cohort(expr17, pheno17, sub17$gsm, as.numeric(sub17$ipw_weight), fk_lbl17)
    t53 <- run_limma_cohort(expr53, pheno53, sub53$gsm, as.numeric(sub53$ipw_weight), fk_lbl53)

    n17 <- nrow(sub17)
    n53 <- nrow(sub53)
    z_meta <- (sqrt(n17) * t17 + sqrt(n53) * t53) / sqrt(n17 + n53)
    conc <- (sign(t17) == sign(t53)) & (t17 != 0) & (t53 != 0)

    ord <- order(!conc, -abs(z_meta))[1:min(K, length(z_meta))]
    out_list[[i]] <- data.frame(
      fold_key = fk,
      rank = seq_along(ord),
      gene = common_g[ord],
      stat = as.numeric(z_meta[ord]),
      concordant = as.logical(conc[ord]),
      stringsAsFactors = FALSE
    )
  }
  res_df <- do.call(rbind, out_list)
  write.csv(res_df, out_csv, row.names = FALSE, quote = FALSE)
  cat(sprintf("LIMMA_IPW_DUAL_DONE folds=%d rows=%d\n", length(fold_keys), nrow(res_df)))

} else {
  stop(paste("Unknown mode:", mode))
}
