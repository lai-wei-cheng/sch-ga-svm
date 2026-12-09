# clusterProfiler GO & KEGG Pathway Enrichment + SHAP Summary Plot for v4 Dual-Cohort Genes
args <- commandArgs(trailingOnly = TRUE)
in_dir <- ifelse(length(args) >= 1, args[1], "/content")
out_dir <- ifelse(length(args) >= 2, args[2], "/content/cp_out")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

Sys.setenv(MAKEFLAGS = "-j4")
options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 4)

if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", quiet = TRUE, Ncpus = 4)
}
needed <- c("clusterProfiler", "org.Hs.eg.db", "enrichplot", "ggplot2")
missing <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  cat("Installing missing R packages:", paste(missing, collapse = ", "), "\n")
  BiocManager::install(missing, update = FALSE, ask = FALSE, Ncpus = 4)
}

suppressPackageStartupMessages({
  library(clusterProfiler)
  library(org.Hs.eg.db)
  library(enrichplot)
  library(ggplot2)
})

# 1. Load 10 Final Locked Genes (4D) & Top 150 Dual-Cohort Concordant Pool (FULL)
final_df <- read.csv(file.path(in_dir, "final_model_4D_Dual_Clean_Gene.csv"), stringsAsFactors = FALSE)
pools_df <- read.csv(file.path(in_dir, "limma_pools_dual_v4.csv"), stringsAsFactors = FALSE)
freq_df <- read.csv(file.path(in_dir, "feature_frequency_4D_Dual_Clean_Gene.csv"), stringsAsFactors = FALSE)

genes_10 <- final_df$feature
genes_150 <- pools_df$gene[pools_df$fold_key == "FULL"]
universe_genes <- freq_df$feature

cat(sprintf("Loaded: final_10=%d, dual_pool=%d, universe=%d\n", length(genes_10), length(genes_150), length(universe_genes)))

# Map Gene Symbols -> Entrez IDs
map_10 <- bitr(genes_10, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db)
map_150 <- bitr(genes_150, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db)
map_univ <- bitr(universe_genes, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db)

cat(sprintf("Mapped Entrez: final_10=%d/%d, dual_pool=%d/%d, universe=%d/%d\n",
            nrow(map_10), length(genes_10), nrow(map_150), length(genes_150), nrow(map_univ), length(universe_genes)))

# 2. Annotate exact GO & KEGG terms for the 10 Final Locked Genes (relaxed cutoff to inspect all pathways)
ego_10 <- enrichGO(
  gene          = map_10$ENTREZID,
  universe      = map_univ$ENTREZID,
  OrgDb         = org.Hs.eg.db,
  ont           = "ALL",
  pAdjustMethod = "BH",
  pvalueCutoff  = 1.0,
  qvalueCutoff  = 1.0,
  readable      = TRUE
)
ego_10_df <- as.data.frame(ego_10)
write.csv(ego_10_df, file.path(out_dir, "clusterProfiler_GO_final10.csv"), row.names = FALSE)
cat(sprintf("GO terms mapped to final 10 genes: %d (p<0.05: %d)\n", nrow(ego_10_df), sum(ego_10_df$pvalue < 0.05)))

ekegg_10 <- tryCatch(
  enrichKEGG(
    gene          = map_10$ENTREZID,
    universe      = map_univ$ENTREZID,
    organism      = "hsa",
    pAdjustMethod = "BH",
    pvalueCutoff  = 1.0,
    qvalueCutoff  = 1.0
  ),
  error = function(e) NULL
)
if (!is.null(ekegg_10) && nrow(as.data.frame(ekegg_10)) > 0) {
  ekegg_10 <- setReadable(ekegg_10, OrgDb = org.Hs.eg.db, keyType = "ENTREZID")
  ekegg_10_df <- as.data.frame(ekegg_10)
  write.csv(ekegg_10_df, file.path(out_dir, "clusterProfiler_KEGG_final10.csv"), row.names = FALSE)
  cat(sprintf("KEGG pathways mapped to final 10 genes: %d (p<0.05: %d)\n", nrow(ekegg_10_df), sum(ekegg_10_df$pvalue < 0.05)))
}

# 3. Enrichment on Dual-Cohort Concordant Top 150 Genes (higher statistical power)
ego_150 <- enrichGO(
  gene          = map_150$ENTREZID,
  universe      = map_univ$ENTREZID,
  OrgDb         = org.Hs.eg.db,
  ont           = "BP",
  pAdjustMethod = "BH",
  pvalueCutoff  = 0.05,
  qvalueCutoff  = 0.20,
  readable      = TRUE
)
ego_150_df <- as.data.frame(ego_150)
write.csv(ego_150_df, file.path(out_dir, "clusterProfiler_GOBP_dual150.csv"), row.names = FALSE)
cat(sprintf("Significant GO:BP terms in Dual-150 (FDR<0.20): %d\n", nrow(ego_150_df)))

ekegg_150 <- tryCatch(
  enrichKEGG(
    gene          = map_150$ENTREZID,
    universe      = map_univ$ENTREZID,
    organism      = "hsa",
    pAdjustMethod = "BH",
    pvalueCutoff  = 0.05,
    qvalueCutoff  = 0.20
  ),
  error = function(e) NULL
)
if (!is.null(ekegg_150) && nrow(as.data.frame(ekegg_150)) > 0) {
  ekegg_150 <- setReadable(ekegg_150, OrgDb = org.Hs.eg.db, keyType = "ENTREZID")
  ekegg_150_df <- as.data.frame(ekegg_150)
  write.csv(ekegg_150_df, file.path(out_dir, "clusterProfiler_KEGG_dual150.csv"), row.names = FALSE)
  cat(sprintf("KEGG pathways in Dual-150: %d\n", nrow(ekegg_150_df)))
}

# 4. Plots
# 4a. Dotplot of Top GO terms for Final 10 Genes (by raw p-value if FDR > 0.05)
if (nrow(ego_10_df) > 0) {
  top_10_go <- head(ego_10_df[order(ego_10_df$pvalue), ], 15)
  top_10_go$Description <- factor(top_10_go$Description, levels = rev(top_10_go$Description))
  p_go10 <- ggplot(top_10_go, aes(x = -log10(pvalue), y = Description, size = Count, color = ONTOLOGY)) +
    geom_point(alpha = 0.85) +
    theme_bw(base_size = 11) +
    labs(
      title = "clusterProfiler GO Annotation: 4D Final 10 Genes",
      subtitle = "Top 15 GO terms (background = 12,483 clean brain genes)",
      x = "-log10(raw p-value)",
      y = NULL
    )
  ggsave(file.path(out_dir, "clusterProfiler_GO_final10.png"), p_go10, width = 9.5, height = 5.8, dpi = 200)
}

# 4b. Dotplot of Dual-150 GO:BP if any terms
if (nrow(ego_150_df) > 0) {
  p_go150 <- dotplot(ego_150, showCategory = min(15, nrow(ego_150_df)), title = "clusterProfiler GO:BP (Dual-Cohort Top 150 Concordant Genes)")
  ggsave(file.path(out_dir, "clusterProfiler_GOBP_dual150.png"), p_go150, width = 9.0, height = 6.0, dpi = 200)
}

# 4c. SHAP Importance Bar Plot for 4C Pathways & 4D Genes
final_df$Direction <- ifelse(final_df$coef >= 0, "Risk (+)", "Protective (-)")
final_df$feature <- factor(final_df$feature, levels = rev(final_df$feature))
p_shap_4d <- ggplot(final_df, aes(x = mean_abs_shap, y = feature, fill = Direction)) +
  geom_col(alpha = 0.9) +
  scale_fill_manual(values = c("Risk (+)" = "#d62728", "Protective (-)" = "#1f77b4")) +
  theme_bw(base_size = 11) +
  labs(
    title = "Linear SHAP Feature Importance (4D_Dual_Clean_Gene)",
    x = "Mean |SHAP| (Impact on SVM Decision Score)",
    y = NULL
  )
ggsave(file.path(out_dir, "shap_4D_genes.png"), p_shap_4d, width = 7.5, height = 4.6, dpi = 200)

final_4c <- read.csv(file.path(in_dir, "final_model_4C_Dual_CNS_Pathway.csv"), stringsAsFactors = FALSE)
final_4c$Direction <- ifelse(final_4c$coef >= 0, "Risk (+)", "Protective (-)")
final_4c$feature <- factor(final_4c$feature, levels = rev(final_4c$feature))
p_shap_4c <- ggplot(final_4c, aes(x = mean_abs_shap, y = feature, fill = Direction)) +
  geom_col(alpha = 0.9) +
  scale_fill_manual(values = c("Risk (+)" = "#d62728", "Protective (-)" = "#1f77b4")) +
  theme_bw(base_size = 10.5) +
  labs(
    title = "Linear SHAP Feature Importance (4C_Dual_CNS_Pathway)",
    x = "Mean |SHAP| (Impact on SVM Decision Score)",
    y = NULL
  )
ggsave(file.path(out_dir, "shap_4C_pathways.png"), p_shap_4c, width = 9.5, height = 4.0, dpi = 200)

cat("CLUSTERPROFILER_AND_SHAP_DONE\n")
