D <- "obj/bib_closure/p0"
library(data.table)
m <- fread(file.path(D,"manifest.tsv"))
codes <- c(COPD="J10_COPD",IPF="IPF",Aortic_Dissection="I9_AORTDIS",AAA_FinnGen="I9_ABAORTANEUR")
a <- m[match(codes,phenocode),.(trait=names(codes),endpoint=phenocode,N_case=num_cases,N_control=num_controls)]
a <- rbind(a,data.table(trait=c("AAA","T2D"),endpoint=c("AAAgen","Mahajan2018_noUKB"),N_case=c(39221,55005),N_control=c(1086107,400308)))
a[,N_total:=N_case+N_control]
a[,N_eff:=4/(1/N_case+1/N_control)]
stopifnot(all(is.finite(a$N_eff)))
fwrite(a,file.path(D,"counts.tsv"),sep="\t")
jobs0 <- unique(fread("results/bib_closure/stageB2_sota_9methods.tsv")[trait%in%a$trait,.(set="real",gene,trait,n_snps)])
jobs0 <- rbind(jobs0,copy(jobs0[trait=="AAA"])[,c("set","trait"):=list("finn","AAA_FinnGen")])
jobs0 <- merge(jobs0,a,by="trait")[order(-n_snps)]
stopifnot(nrow(jobs0)==35)
# Reuse frozen fit routines, redirect outputs and insert finite GWAS n before fitting.
load_run <- function(kind) {
  lines <- readLines(paste0("scripts/bib_",kind,".R"))
  lines <- lines[seq_len(grep("^args <-",lines)-1)]
  lines <- sub('^out <- .*','out <- file.path(D,"sota")',lines)
  lines <- sub('file.path(obj,"pairwise",','file.path(D,"pairwise",',lines,fixed=TRUE)
  lines <- sub('if(set=="finn") for','for',lines,fixed=TRUE)
  lines <- sub('file.path(path,paste("safe"','file.path(destdir,paste("safe"',lines,fixed=TRUE)
  lines <- sub('if(sim) {x$N','if(!sim && k==4) x$N <- get_n(dd,k)\n          if(sim) {x$N',lines,fixed=TRUE)
  lines <- sub('R <- as.matrix','d$n4 <- rep(current_n,nrow(d))\n  R <- as.matrix',lines,fixed=TRUE)
  lines <- sub('dest <- file.path(out,','dest <- file.path(if(total) file.path(D,"total") else out,',lines,fixed=TRUE)
  lines <- sub('lapply(c("HyPrColoc","ColocBoost"),','lapply(if(total) "ColocBoost" else c("HyPrColoc","ColocBoost"),',lines,fixed=TRUE)
  eval(parse(text=lines),envir=.GlobalEnv)
  run
}
pair <- load_run("pairwise")
sota <- load_run("sota")
for(k in c("pairwise","total")) dir.create(file.path(D,k),showWarnings=FALSE)
setDTthreads(1)
fitjob <- function(i){
  h <- jobs0[i]
  destdir <<- file.path(D,h$set,h$gene)
  dir.create(destdir,recursive=TRUE,showWarnings=FALSE)
  current_n <<- h$N_eff
  total <<- FALSE
  pair(h$set,h$gene)
  sota(h$set,h$gene)
  total <<- TRUE
  current_n <<- h$N_total
  sota(h$set,h$gene)
  print(h$gene)
  TRUE
}
ok <- parallel::mclapply(seq_len(nrow(jobs0)),fitjob,mc.cores=as.integer(commandArgs(TRUE)[1]),mc.preschedule=FALSE)
stopifnot(all(vapply(ok,isTRUE,logical(1))))
