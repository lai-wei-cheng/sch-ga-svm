args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript rma_preprocess.R <manifest_csv> <out_csv>")
}
manifest_csv <- args[1]
out_csv <- args[2]

suppressPackageStartupMessages({
  library(affy)
  library(hgu133plus2cdf)
})

df <- read.csv(manifest_csv, stringsAsFactors = FALSE)
if (nrow(df) == 0) stop("Empty manifest")
if (!all(file.exists(df$cel_path))) {
  stop("Some CEL files do not exist on disk")
}

rel_paths <- sub("^/content/", "", df$cel_path)
eset <- justRMA(filenames = rel_paths, celfile.path = "/content")
mat <- exprs(eset)

if (ncol(mat) != nrow(df)) {
  stop(sprintf("Sample count mismatch: ncol(mat)=%d vs nrow(df)=%d", ncol(mat), nrow(df)))
}
colnames(mat) <- df$gsm

cat(sprintf(
  "RMA complete: probes=%d, samples=%d, median=%.4f, q99=%.4f\n",
  nrow(mat), ncol(mat), median(mat), as.numeric(quantile(mat, 0.99))
))

out_df <- data.frame(probe_id = rownames(mat), mat, check.names = FALSE)
write.csv(out_df, out_csv, row.names = FALSE, quote = FALSE)

# Mistry et al. (2013) QC: Extract .CEL ScanDate header without external packages
parse_cel_scandate <- function(fpath) {
  con <- if (grepl("\\.gz$", fpath, ignore.case = TRUE)) gzfile(fpath, "rb") else file(fpath, "rb")
  on.exit(close(con), add = TRUE)
  raw_bytes <- readBin(con, what = "raw", n = 16384)
  if (length(raw_bytes) == 0) return(NA_character_)
  nz <- raw_bytes[raw_bytes != as.raw(0)]
  nz <- nz[nz >= as.raw(32) & nz <= as.raw(126)]
  txt <- rawToChar(nz)
  m1 <- regmatches(txt, regexpr("\\b(0[1-9]|1[0-2])/(0[1-9]|[12][0-9]|3[01])/([0-9]{2}|[0-9]{4})\\b", txt, perl = TRUE))
  if (length(m1) > 0 && nzchar(m1)) {
    p <- strsplit(m1, "/")[[1]]
    yr <- if (nchar(p[3]) == 2) sprintf("%04d", ifelse(as.integer(p[3]) >= 90, 1900 + as.integer(p[3]), 2000 + as.integer(p[3]))) else p[3]
    return(sprintf("%s-%s-%s", yr, p[1], p[2]))
  }
  m2 <- regmatches(txt, regexpr("\\b20[0-9]{2}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])\\b", txt, perl = TRUE))
  if (length(m2) > 0 && nzchar(m2)) return(m2)
  return(NA_character_)
}

scan_dates <- vapply(df$cel_path, parse_cel_scandate, character(1))
sd_df <- data.frame(gsm = df$gsm, scan_date = as.character(scan_dates), stringsAsFactors = FALSE)
write.csv(sd_df, paste0(out_csv, ".scandate.csv"), row.names = FALSE)
cat(sprintf("ScanDate extracted: %d/%d samples across %d unique dates\n",
            sum(!is.na(scan_dates)), length(scan_dates), length(unique(na.omit(scan_dates)))))
