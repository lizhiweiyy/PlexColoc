#!/usr/bin/env Rscript
# Minimal R wrapper demonstration for PlexColoc (zero reticulate dependency).
# Run from the repository root:
#   Rscript examples/r_interface_demo.R

source("R/plexcoloc_r_interface.R")

set.seed(42)
p <- 150
beta <- matrix(rnorm(p * 5, 0, 0.03), nrow = p, ncol = 5)
se   <- matrix(0.03, nrow = p, ncol = 5)

# Absent layer (sQTL = column 4 in 1-based R indexing) must be NA, never 0
beta[, 4] <- NA_real_
se[, 4]   <- NA_real_

# Inject a concordant regulatory signal at SNP 50 across Olink, SomaScan, eQTL, GWAS
beta[50, c(1, 2, 3, 5)] <- c(0.30, 0.28, 0.25, 0.15)

out_json <- tempfile(fileext = ".json")
py_bin <- Sys.getenv("PLEXCOLOC_PYTHON", unset = "python3")
res <- plexcoloc(beta, se, output = out_json, python = py_bin)
cat(paste(res, collapse = "\n"), "\n")
unlink(out_json)
