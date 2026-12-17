# Split long ColocBoost jobs so the two sample sizes can run concurrently.
src=readLines("scripts/p0_fair.R")
eval(parse(text=src[1:31]))
h=jobs0[gene==commandArgs(TRUE)[1]&set=="real"]
stopifnot(nrow(h)==1)
total=commandArgs(TRUE)[2]=="total"
current_n=if(total) h$N_total else h$N_eff
sota(h$set,h$gene)
