source("R/plexcoloc_susie.R")
library(susieR)
library(data.table)
setDTthreads(1)
D="obj/bib_closure/p0"
stopifnot(all(unlist(parallel::mclapply(0:49,function(i){
  r=as.matrix(fread(sprintf("obj/stageA/ld_%03d.tsv",i),header=FALSE))
  x=as.matrix(fread(sprintf("%s/z%d.tsv",D,i),header=FALSE))
  attr(r,"eigen")=eigen(r,symmetric=TRUE)
  for(k in c(0,1,2,4)){
    a=ldsafe_fit(x[,k+1],x[,k+6],r,c(35000,35000,500,NA,200000)[k+1],3,"r_mod",.15)
    for(key in c("z","se")) fwrite(as.data.table(a$scores[[key]]),sprintf("%s/%d.%d.%s.tsv",D,i,k,key),col.names=FALSE,sep="\t")
  }
  TRUE
},mc.cores=6))))
