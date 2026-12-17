# The file protocol and batch benchmarks share this implementation.
conditional_scores <- function(f, z, se, R, n, naive=FALSE) {
  cs <- f$sets$cs_index
  ids <- if (length(cs)) cs else which.max(f$lbf)
  if (!f$converged) ids <- which.max(f$lbf)
  if (!f$converged || (!naive && length(cs) <= 1L)) {
    scores <- matrix(z, nrow=1)
  } else {
    adj <- if (is.finite(n)) sqrt((n-1)/(z^2+n-2)) else 1
    means <- f$alpha * f$mu
    if (is.finite(n)) means <- means * sqrt(n-1)
    eligible <- if (naive) seq_len(nrow(means)) else cs
    scores <- t(vapply(ids, function(l) {
      others <- means[setdiff(eligible, l), , drop=FALSE]
      z*adj - drop(R %*% colSums(others))
    }, numeric(length(z))))
    se <- se / adj
  }
  list(z=scores, se=matrix(se,nrow(scores),length(z),byrow=TRUE),
       alpha=f$alpha[ids,,drop=FALSE], lbf=f$lbf_variable[ids,,drop=FALSE])
}

ldsafe_fit <- function(z,se,R,n,L,strategy,threshold) {
  strategy <- match.arg(strategy,c("gate","r_mod","cs_only","naive"))
  diagnostic <- strategy %in% c("gate","r_mod")
  params <- list(z=z,R=R)
  if (is.finite(n)) params$n <- n
  s <- if (diagnostic) do.call(susieR::estimate_s_rss,params) else NA_real_
  if (diagnostic && (!is.finite(s) || s<0 || s>1)) stop("invalid LD diagnostic")
  fallback <- strategy=="gate" && s>threshold
  flags <- integer()
  if (strategy=="r_mod") {
    qc <- do.call(susieR::kriging_rss,c(params,list(s=s)))$conditional_dist
    flags <- which(qc$logLR>2 & abs(qc$z)>2)
    R <- (1-s)*R + s*diag(length(z))
    attr(R,"eigen") <- NULL
  }
  params$R <- R
  fit <- function(iter,init=NULL) do.call(susieR::susie_rss,c(params,list(
    L=if (fallback) 1L else L,estimate_residual_variance=FALSE,
    max_iter=iter,s_init=init)))
  f <- fit(200)
  if (!f$converged) f <- fit(1000,f)
  list(scores=conditional_scores(f,z,se,R,n,strategy=="naive"),
       status=list(converged=f$converged,credible_sets=length(f$sets$cs_index),
                   s_hat=s,ld_fallback=fallback,kriging_flags=flags))
}

if (sys.nframe()==0L) {
  args <- commandArgs(TRUE)
  d <- args[1]
  readvec <- function(key) scan(file.path(d,paste0(key,".tsv")),quiet=TRUE)
  R <- as.matrix(read.table(file.path(d,"ld.tsv"),header=FALSE))
  res <- ldsafe_fit(readvec("z"),readvec("se"),R,as.numeric(args[2]),
                    as.integer(args[3]),if(length(args)>=4) args[4] else "r_mod",
                    if(length(args)>=5) as.numeric(args[5]) else .15)
  for (nm in names(res$scores)) write.table(res$scores[[nm]],
      file.path(d,paste0("out_",nm,".tsv")),row.names=FALSE,col.names=FALSE,
      quote=FALSE,sep="\t")
  jsonlite::write_json(res$status,file.path(d,"status.json"),auto_unbox=TRUE,
                       digits=NA,na="null")
}
