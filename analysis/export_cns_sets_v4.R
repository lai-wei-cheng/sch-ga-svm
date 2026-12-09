args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript export_cns_sets_v4.R <out_csv>")
}
out_csv <- args[1]

suppressPackageStartupMessages({
  library(msigdbr)
})

fetch_msig <- function(cat_code, sub_code = NULL) {
  fml <- names(formals(msigdbr))
  if ("collection" %in% fml) {
    if (is.null(sub_code)) {
      msigdbr(species = "Homo sapiens", collection = cat_code)
    } else {
      msigdbr(species = "Homo sapiens", collection = cat_code, subcollection = sub_code)
    }
  } else {
    if (is.null(sub_code)) {
      msigdbr(species = "Homo sapiens", category = cat_code)
    } else {
      msigdbr(species = "Homo sapiens", category = cat_code, subcategory = sub_code)
    }
  }
}

safe_fetch <- function(cat_code, sub_codes) {
  for (sc in sub_codes) {
    res <- tryCatch(fetch_msig(cat_code, sc), error = function(e) data.frame())
    if (nrow(res) > 0) return(res)
  }
  return(data.frame())
}

df_h <- tryCatch(fetch_msig("H"), error = function(e) data.frame())
df_kegg <- safe_fetch("C2", c("CP:KEGG_LEGACY", "CP:KEGG_MEDICUS", "CP:KEGG"))
df_react <- safe_fetch("C2", c("CP:REACTOME"))
df_wp <- safe_fetch("C2", c("CP:WIKIPATHWAYS"))
df_gobp <- safe_fetch("C5", c("GO:BP"))
df_gocc <- safe_fetch("C5", c("GO:CC"))

parts <- list(df_h, df_kegg, df_react, df_wp, df_gobp, df_gocc)
keep_cols <- c("gs_name", "gene_symbol")
valid_parts <- list()
for (p in parts) {
  if (nrow(p) > 0 && all(keep_cols %in% colnames(p))) {
    valid_parts[[length(valid_parts) + 1]] <- p[, keep_cols]
  }
}

df_all <- do.call(rbind, valid_parts)
df_all <- df_all[!is.na(df_all$gene_symbol) & df_all$gene_symbol != "", ]

inc_pat <- paste0(
  "SYNAP|NEUROTRANSMIT|GLUTAMAT|GABA|DOPAMIN|SEROTON|AXON|DENDRIT|VESICLE|",
  "CALCIUM|POTASSIUM|ION_CHANNEL|PLASTICITY|POTENTIATION|",
  "OXIDATIVE_PHOSPHORYLATION|MITOCHONDRI|RESPIRATORY_ELECTRON|TCA_CYCLE|",
  "CITRIC_ACID|ATP_SYNTH|GLYCOLYSIS|GLUTATHIONE|REACTIVE_OXYGEN|",
  "ASTROCYT|OLIGODENDRO|MYELIN|MICROGLIA|COMPLEMENT|INTERFERON|NFKB|TNFA|IL6|INFLAMMAT|",
  "AUTOPHAGY|PROTEASOME|UBIQUITIN|UNFOLDED_PROTEIN|MTORC1|WNT|BDNF|NEUROTROPH|MAPK|CREB|",
  "CIRCADIAN|HYPOXIA|APOPTOSIS"
)

exc_pat <- paste0(
  "RENAL|KIDNEY|TUBULE|PANCREA|PROSTAT|BREAST|MAMMARY|MELANOMA|LEUKEMIA|LYMPHOMA|",
  "CARCINOMA|SARCOMA|GLIOMA|SPERM|OOCYTE|TESTIS|OVAR|PLACENTA|CARDIAC_MUSCLE|HEART|",
  "BILE|HEPAT|LIVER|INTESTIN|COLON|GASTRIC|LUNG|BRONCH|SKIN|KERATIN|BONE|OSTEOBLAST|",
  "ODONTO|OLFACTORY|TASTE|RETINA|LENS"
)

keep_idx <- grepl(inc_pat, df_all$gs_name, ignore.case = TRUE) &
            !grepl(exc_pat, df_all$gs_name, ignore.case = TRUE)
df_cns <- unique(df_all[keep_idx, ])
colnames(df_cns) <- c("pathway", "gene")

write.csv(df_cns, out_csv, row.names = FALSE, quote = FALSE)
cat(sprintf(
  "CNS_MSIGDB_OK raw_pathways=%d filtered_pathways=%d rows=%d\n",
  length(unique(df_all$gs_name)),
  length(unique(df_cns$pathway)),
  nrow(df_cns)
))
