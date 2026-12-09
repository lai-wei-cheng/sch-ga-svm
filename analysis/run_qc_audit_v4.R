# Cross-Cohort QC Audit (Mistry et al. 2013 Best Practices):
# 1. Inter-sample Correlation (IAC) Outlier Detection on RMA Expression Matrices
# 2. Affymetrix .CEL ScanDate Batch Extraction & Confounding Audit

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else "C:/Users/laiweicheng/.gemini/antigravity/scratch/personal-hub/schizophrenia-ga-svm/analysis/output_v4"
cel_root <- if (length(args) >= 2) args[2] else "C:/Users/laiweicheng/.gemini/antigravity/brain/d66285ec-4fe5-4388-b56d-67e22109c9b9/scratch/cel_qc"

parse_cel_scandate <- function(fpath) {
  con <- if (grepl("\\.gz$", fpath, ignore.case = TRUE)) gzfile(fpath, "rb") else file(fpath, "rb")
  on.exit(close(con), add = TRUE)
  raw_bytes <- readBin(con, what = "raw", n = 16384)
  if (length(raw_bytes) == 0) return(NA_character_)

  # Keep printable ASCII (handle both ASCII CEL v3 and UTF-16BE Calvin CEL v4 by stripping 0x00)
  nz <- raw_bytes[raw_bytes != as.raw(0)]
  nz <- nz[nz >= as.raw(32) & nz <= as.raw(126)]
  txt <- rawToChar(nz)

  # Pattern 1: MM/DD/YY or MM/DD/YYYY (e.g. 04/15/08 14:23:11)
  m1 <- regmatches(txt, regexpr("\\b(0[1-9]|1[0-2])/(0[1-9]|[12][0-9]|3[01])/([0-9]{2}|[0-9]{4})\\b", txt, perl = TRUE))
  if (length(m1) > 0 && nzchar(m1)) {
    parts <- strsplit(m1, "/")[[1]]
    yr <- parts[3]
    if (nchar(yr) == 2) {
      yr_num <- as.integer(yr)
      yr <- sprintf("%04d", ifelse(yr_num >= 90, 1900 + yr_num, 2000 + yr_num))
    }
    return(sprintf("%s-%s-%s", yr, parts[1], parts[2]))
  }

  # Pattern 2: YYYY-MM-DD (Calvin ISO format, e.g. 2009-11-04T...)
  m2 <- regmatches(txt, regexpr("\\b20[0-9]{2}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])\\b", txt, perl = TRUE))
  if (length(m2) > 0 && nzchar(m2)) return(m2)

  return(NA_character_)
}

cohorts <- c("GSE17612", "GSE53987", "GSE21138")
iac_rows <- list()
batch_rows <- list()
pca_store <- list()

# Load pre-extracted ScanDate CSV if present
scandate_txt <- file.path(cel_root, "scandate_raw.txt")
pre_sd <- NULL
if (file.exists(scandate_txt)) {
  con_sd <- file(scandate_txt, encoding = "UTF-16LE")
  lines <- tryCatch(readLines(con_sd, warn = FALSE), error = function(e) character(0))
  close(con_sd)
  if (length(lines) == 0 || !any(grepl("CEL_SCANDATE_CSV_START", lines))) {
    lines <- readLines(scandate_txt, warn = FALSE)
  }
  lines <- trimws(lines)
  s_idx <- which(lines == "CEL_SCANDATE_CSV_START")
  e_idx <- which(lines == "CEL_SCANDATE_CSV_END")
  if (length(s_idx) > 0 && length(e_idx) > 0 && e_idx[1] > s_idx[1] + 1) {
    csv_lines <- lines[(s_idx[1] + 1):(e_idx[1] - 1)]
    csv_lines <- csv_lines[!grepl("^#", csv_lines) & nzchar(csv_lines)]
    pre_sd <- read.csv(textConnection(paste(csv_lines, collapse = "\n")), stringsAsFactors = FALSE)
  }
}

for (gse in cohorts) {
  ph_path <- file.path(out_dir, sprintf("phenotype_clean_%s.csv", gse))
  if (!file.exists(ph_path)) next
  ph <- read.csv(ph_path, row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
  gsms <- rownames(ph)

  # --- Part A: ScanDate from pre-extracted table or .CEL / .CEL.gz ---
  if (!is.null(pre_sd) && any(pre_sd$cohort == gse)) {
    sub_sd <- pre_sd[pre_sd$cohort == gse, , drop = FALSE]
    gsm_map <- setNames(sub_sd$scan_date, sub_sd$gsm)
    df_b <- data.frame(
      cohort = gse,
      gsm = gsms,
      diagnosis = ph[gsms, "diagnosis"],
      pH = if ("pH" %in% colnames(ph)) ph[gsms, "pH"] else NA_real_,
      scan_date = ifelse(gsms %in% names(gsm_map), as.character(gsm_map[gsms]), NA_character_),
      stringsAsFactors = FALSE
    )
    df_b$scan_date[df_b$scan_date == "NA" | df_b$scan_date == ""] <- NA_character_
    batch_rows[[gse]] <- df_b

    valid_b <- df_b[!is.na(df_b$scan_date), ]
    n_batches <- length(unique(valid_b$scan_date))
    p_fisher <- NA_real_
    if (n_batches > 1 && length(unique(valid_b$diagnosis)) == 2) {
      tab <- table(valid_b$scan_date, valid_b$diagnosis)
      p_fisher <- tryCatch(fisher.test(tab, simulate.p.value = TRUE, B = 5000)$p.value, error = function(e) NA_real_)
    }
    cat(sprintf("[ScanDate] %s: parsed=%d/%d | n_batches=%d | diag_vs_batch_p=%.4g\n",
                gse, nrow(valid_b), nrow(df_b), n_batches, ifelse(is.na(p_fisher), 1.0, p_fisher)))
  } else {
    gse_cel_dir <- file.path(cel_root, gse)
    if (dir.exists(gse_cel_dir)) {
      cel_files <- list.files(gse_cel_dir, pattern = "\\.cel(\\.gz)?$", ignore.case = TRUE, recursive = TRUE, full.names = TRUE)
      if (length(cel_files) > 0) {
        gsm_map <- setNames(rep(NA_character_, length(gsms)), gsms)
        for (cf in cel_files) {
          m_gsm <- regmatches(basename(cf), regexpr("GSM[0-9]+", basename(cf)))
          if (length(m_gsm) > 0 && m_gsm %in% gsms && is.na(gsm_map[m_gsm])) {
            gsm_map[m_gsm] <- parse_cel_scandate(cf)
          }
        }
        df_b <- data.frame(
          cohort = gse,
          gsm = gsms,
          diagnosis = ph[gsms, "diagnosis"],
          pH = if ("pH" %in% colnames(ph)) ph[gsms, "pH"] else NA_real_,
          scan_date = as.character(gsm_map[gsms]),
          stringsAsFactors = FALSE
        )
        batch_rows[[gse]] <- df_b

        valid_b <- df_b[!is.na(df_b$scan_date), ]
        n_batches <- length(unique(valid_b$scan_date))
        p_fisher <- NA_real_
        if (n_batches > 1 && length(unique(valid_b$diagnosis)) == 2) {
          tab <- table(valid_b$scan_date, valid_b$diagnosis)
          p_fisher <- tryCatch(fisher.test(tab, simulate.p.value = TRUE, B = 5000)$p.value, error = function(e) NA_real_)
        }
        cat(sprintf("[ScanDate] %s: parsed=%d/%d | n_batches=%d | diag_vs_batch_p=%.4g\n",
                    gse, nrow(valid_b), nrow(df_b), n_batches, ifelse(is.na(p_fisher), 1.0, p_fisher)))
      }
    }
  }

  # --- Part B: Inter-sample Correlation (IAC) on clean_expr_*.csv ---
  expr_path <- file.path(out_dir, sprintf("clean_expr_%s.csv", gse))
  if (file.exists(expr_path)) {
    expr_df <- read.csv(expr_path, row.names = 1, check.names = FALSE)
    common_gsms <- intersect(gsms, colnames(expr_df))
    mat <- as.matrix(expr_df[, common_gsms, drop = FALSE])
    cmat <- cor(mat, method = "pearson", use = "pairwise.complete.obs")
    diag(cmat) <- NA_real_
    mean_iac <- apply(cmat, 1, mean, na.rm = TRUE)
    z_iac <- (mean_iac - mean(mean_iac)) / sd(mean_iac)

    df_iac <- data.frame(
      cohort = gse,
      gsm = common_gsms,
      diagnosis = ph[common_gsms, "diagnosis"],
      pH = if ("pH" %in% colnames(ph)) ph[common_gsms, "pH"] else NA_real_,
      mean_iac = as.numeric(mean_iac[common_gsms]),
      z_iac = as.numeric(z_iac[common_gsms]),
      outlier_z_lt_neg2 = as.logical(z_iac[common_gsms] < -2.0),
      outlier_z_lt_neg3 = as.logical(z_iac[common_gsms] < -3.0),
      stringsAsFactors = FALSE
    )
    iac_rows[[gse]] <- df_iac

    cat(sprintf("[IAC] %s: n=%d | mean_r=%.4f (min=%.4f, max=%.4f) | z<-2: %d | z<-3: %d\n",
                gse, nrow(df_iac), mean(mean_iac), min(mean_iac), max(mean_iac),
                sum(df_iac$outlier_z_lt_neg2), sum(df_iac$outlier_z_lt_neg3)))

    # PCA variance explained by ScanDate vs Diagnosis vs pH
    pca <- prcomp(t(mat), center = TRUE, scale. = FALSE)
    ve <- (pca$sdev^2) / sum(pca$sdev^2)
    pc_df <- data.frame(gsm = common_gsms, PC1 = pca$x[, 1], PC2 = pca$x[, 2],
                        diagnosis = ph[common_gsms, "diagnosis"], stringsAsFactors = FALSE)
    if (!is.null(batch_rows[[gse]])) {
      b_sub <- batch_rows[[gse]]
      rownames(b_sub) <- b_sub$gsm
      pc_df$scan_date <- b_sub[common_gsms, "scan_date"]
      ok <- !is.na(pc_df$scan_date)
      if (sum(ok) > 5 && length(unique(pc_df$scan_date[ok])) > 1) {
        r2_pc1_batch <- summary(lm(PC1 ~ factor(scan_date), data = pc_df[ok, ]))$r.squared
        r2_pc2_batch <- summary(lm(PC2 ~ factor(scan_date), data = pc_df[ok, ]))$r.squared
        r2_pc1_diag <- summary(lm(PC1 ~ diagnosis, data = pc_df[ok, ]))$r.squared
        cat(sprintf("[PCA-Batch] %s: PC1_var=%.1f%% (Batch R2=%.3f, Diag R2=%.3f) | PC2_var=%.1f%% (Batch R2=%.3f)\n",
                    gse, ve[1] * 100, r2_pc1_batch, r2_pc1_diag, ve[2] * 100, r2_pc2_batch))
      }
    }
    pca_store[[gse]] <- list(pc_df = pc_df, ve = ve)
  }
}

if (length(batch_rows) > 0) {
  batch_all <- do.call(rbind, batch_rows)
  write.csv(batch_all, file.path(out_dir, "qc_cel_scandate_v4.csv"), row.names = FALSE)
}
if (length(iac_rows) > 0) {
  iac_all <- do.call(rbind, iac_rows)
  write.csv(iac_all, file.path(out_dir, "qc_iac_outliers_v4.csv"), row.names = FALSE)

  # Plot 2-panel diagnostic figure
  png(file.path(out_dir, "qc_mistry_audit_v4.png"), width = 1350, height = 560, res = 150)
  par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1.5))

  # Panel A: IAC z-scores
  iac_all$idx <- seq_len(nrow(iac_all))
  cols <- ifelse(iac_all$cohort == "GSE17612", "#2b6cb0", "#2f855a")
  pchs <- ifelse(iac_all$outlier_z_lt_neg2, 17, 19)
  plot(iac_all$idx, iac_all$z_iac, col = cols, pch = pchs, cex = 0.95,
       xlab = "Sample Index (GSE17612 | GSE53987)", ylab = "Inter-Sample Correlation Z-score",
       main = "A. Sample Quality & Outlier Check (IAC)")
  abline(h = -2, col = "#dd6b20", lty = 2, lwd = 1.5)
  abline(h = -3, col = "#c53030", lty = 2, lwd = 1.5)
  legend("bottomleft", legend = c("GSE17612", "GSE53987", "z < -2 (Warn)", "z < -3 (Severe)"),
         col = c("#2b6cb0", "#2f855a", "#dd6b20", "#c53030"),
         pch = c(19, 19, NA, NA), lty = c(NA, NA, 2, 2), bty = "n", cex = 0.8)

  # Panel B: GSE17612 PCA colored by ScanDate (if available) or Diagnosis
  if ("GSE17612" %in% names(pca_store)) {
    pd <- pca_store[["GSE17612"]]$pc_df
    ve <- pca_store[["GSE17612"]]$ve
    if ("scan_date" %in% colnames(pd) && sum(!is.na(pd$scan_date)) > 0) {
      uf <- factor(ifelse(is.na(pd$scan_date), "Unknown", pd$scan_date))
      pal <- rainbow(max(length(levels(uf)), 3))
      plot(pd$PC1, pd$PC2, col = pal[as.integer(uf)], pch = ifelse(pd$diagnosis == 1, 17, 19),
           xlab = sprintf("PC1 (%.1f%%)", ve[1] * 100), ylab = sprintf("PC2 (%.1f%%)", ve[2] * 100),
           main = "B. GSE17612 PCA Colored by CEL ScanDate")
    } else {
      plot(pd$PC1, pd$PC2, col = ifelse(pd$diagnosis == 1, "#c53030", "#2b6cb0"),
           pch = ifelse(pd$diagnosis == 1, 17, 19),
           xlab = sprintf("PC1 (%.1f%%)", ve[1] * 100), ylab = sprintf("PC2 (%.1f%%)", ve[2] * 100),
           main = "B. GSE17612 PCA (Diagnosis)")
    }
  }
  dev.off()
}
cat("QC_AUDIT_DONE\n")
