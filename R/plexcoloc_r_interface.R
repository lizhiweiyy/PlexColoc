# Run an existing local NPZ through the installed Python package.
# No reticulate/jsonlite dependency. Returns the JSON file text invisibly.
# Example: plexcoloc_run('locus.npz', 'posterior.json', python='/path/to/python')
plexcoloc_run <- function(input, output, python='python', susie=FALSE,
                          ld_source=c('none','matched','external'), strategy=NULL,
                          s_thresh=.15, rscript='Rscript') {
 stopifnot(file.exists(input),nzchar(output))
 ld_source <- match.arg(ld_source)
 args <- c('-m','plexcoloc','run',shQuote(normalizePath(input)),'--output',shQuote(output))
 if (susie) {
  args <- c(args,'--susie','--rscript',shQuote(rscript),'--s-thresh',as.character(s_thresh))
  if (ld_source!='none') args <- c(args, paste0('--',ld_source,'-ld'))
  if (!is.null(strategy)) args <- c(args,'--ld-strategy',match.arg(strategy,c('cs_only','gate','r_mod')))
 }
 status <- system2(python,args)
 if(status != 0) stop('plexcoloc failed with exit status ',status)
 invisible(readLines(output,warn=FALSE))
}
# Direct matrix wrapper writes a TSV and uses numpy, already required by plexcoloc.
plexcoloc <- function(beta,se,output,python='python') {
 stopifnot(is.matrix(beta),identical(dim(beta),dim(se)),ncol(beta)==5)
 d<-tempfile('plexcoloc_');dir.create(d);on.exit(unlink(d,recursive=TRUE))
 write.table(beta,file.path(d,'beta.tsv'),sep='\t',row.names=FALSE,col.names=FALSE,na='nan')
 write.table(se,file.path(d,'se.tsv'),sep='\t',row.names=FALSE,col.names=FALSE,na='nan')
 code<-"import numpy as n,sys;from pathlib import Path;p=Path(sys.argv[1]);n.savez(p/'input.npz',beta=n.loadtxt(p/'beta.tsv'),se=n.loadtxt(p/'se.tsv'))"
 status<-system2(python,c('-c',shQuote(code),shQuote(d)))
 if(status!=0)stop('Failed to serialize matrices')
 plexcoloc_run(file.path(d,'input.npz'),output,python)
}
