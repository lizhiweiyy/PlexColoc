args<-commandArgs(TRUE); root<-normalizePath(args[1]); obj<-file.path(root,'obj/stageA'); out<-file.path(root,'results/stageA')
suppressPackageStartupMessages(library(coloc));suppressPackageStartupMessages(library(susieR));suppressPackageStartupMessages(library(data.table))
meta<-fread(file.path(out,'sim600_manifest.tsv')); dir.create(file.path(obj,'r_components'),showWarnings=FALSE)
fit_one<-function(d,k,R,N) {
 z<-d[[paste0('b',k)]]/d[[paste0('s',k)]]
 f<-susie_rss(z=z,R=R,n=N,L=3,estimate_residual_variance=FALSE,max_iter=100,min_abs_corr=.5)
 if(!f$converged)f<-susie_rss(z=z,R=R,n=N,L=3,estimate_residual_variance=FALSE,max_iter=1000,min_abs_corr=.5,s_init=f)
 f$snp<-d$snp;f
}
dataset<-function(d,k,R,N) list(beta=d[[paste0('b',k)]],varbeta=d[[paste0('s',k)]]^2,snp=d$snp,position=seq_len(nrow(d)),type='quant',sdY=1,N=N,LD=R,MAF=d$maf)
rows<-list();errors<-list(); rr<-1
if(length(args)>1 && args[2]=='resume') {
 previous<-fread(file.path(out,'real_R_predictions.tsv'))
 force<-scan(file.path(obj,'rerun_loci.txt'),quiet=TRUE)
 previous<-previous[!locus %in% force]
 complete<-previous[, .N,by=locus][N==4]$locus
 previous<-previous[locus %in% complete]
 rows<-lapply(seq_len(nrow(previous)),function(i)previous[i]);rr<-length(rows)+1
 meta<-meta[!locus %in% complete]
}
for(ii in seq_len(nrow(meta))) {
 m<-meta[ii]; d<-fread(file.path(obj,sprintf('locus_%03d.tsv',m$locus)));R<-as.matrix(fread(file.path(obj,sprintf('ld_%03d.tsv',m$block)),header=FALSE))
 dimnames(R)<-list(d$snp,d$snp);Ns<-c('0'=35000,'1'=35000,'2'=m$n_eqtl,'4'=200000)
 for(delete in c(FALSE,TRUE)) {
  keep<-rep(TRUE,nrow(d));if(delete && any(d$annotation==1))keep<-rowSums(R[,d$annotation==1,drop=FALSE]^2>=.8)==0
  dd<-d[keep]; rd<-R[keep,keep,drop=FALSE];fits<-list();abfs<-numeric();susies<-numeric();status<-character()
  if(nrow(dd)<2) {abfs<-0;susies<-0;status<-'all_variants_deleted'} else {
   for(k in c(0,1,2,4)) {
    f<-tryCatch(fit_one(dd,k,rd,Ns[as.character(k)]),error=function(e){status<<-c(status,paste('fit',k,conditionMessage(e)));NULL})
    if(!is.null(f) && !f$converged)status<-c(status,paste('nonconverged_layer',k))
    fits[[as.character(k)]]<-f
    if(!delete && !is.null(f)) {
     ids<-f$sets$cs_index;if(is.null(ids)||!length(ids))ids<-which.max(f$lbf)
     N<-Ns[as.character(k)];means<-f$alpha*f$mu*sqrt(N-1);z<-dd[[paste0('b',k)]]/dd[[paste0('s',k)]];adj<-sqrt((N-1)/(z^2+N-2));z_adjusted<-z*adj
     residual<-t(vapply(ids,function(l) z_adjusted-as.vector(rd%*%(colSums(means)-means[l,])),numeric(nrow(dd))))
     if(!f$converged) {residual<-matrix(z,nrow=1);adj<-rep(1,length(z));ids<-which.max(f$lbf)}
     for(nm in c('z','se','alpha','lbf')) {
      x<-switch(nm,z=residual,se=matrix(dd[[paste0('s',k)]]/adj,nrow(residual),nrow(dd),byrow=TRUE),alpha=f$alpha[ids,,drop=FALSE],lbf=f$lbf_variable[ids,,drop=FALSE])
      fwrite(as.data.table(x),file.path(obj,'r_components',sprintf('%03d_%d_%s.tsv',m$locus,k,nm)),sep='\t',col.names=FALSE)
     }
     fwrite(data.table(locus=m$locus,layer=k,converged=f$converged,n_components=length(ids),n_cs=length(f$sets$cs_index)),file.path(obj,'r_components',sprintf('%03d_%d_status.tsv',m$locus,k)),sep='\t')
    }
   }
   for(k in c(0,1,2)) {
    a<-tryCatch(coloc.abf(dataset(dd,k,rd,Ns[as.character(k)]),dataset(dd,4,rd,Ns['4']))$summary['PP.H4.abf'],error=function(e){status<<-c(status,conditionMessage(e));NA_real_})
    abfs<-c(abfs,a)
    s<-tryCatch({
     if(is.null(fits[[as.character(k)]])||is.null(fits[['4']]))stop('missing fit')
     ans<-coloc.susie(fits[[as.character(k)]],fits[['4']])
     if(is.null(ans$summary)||!('PP.H4.abf'%in%names(ans$summary)))0 else max(ans$summary$PP.H4.abf)
    },error=function(e){status<<-c(status,conditionMessage(e));NA_real_})
    susies<-c(susies,s)
   }
  }
  for(method in c('abf','susie')) {
   vals<-if(method=='abf')abfs else susies
   rows[[rr]]<-data.table(locus=m$locus,method=paste0('coloc_',method,if(delete)'_pav_del' else '_raw'),PP_Causal=if(all(is.na(vals)))NA_real_ else max(vals,na.rm=TRUE),status=if(length(status))paste(unique(status),collapse=' | ') else 'ok',retained=nrow(dd));rr<-rr+1
  }
 }
 if(ii%%10==0 || ii==nrow(meta)) {fwrite(rbindlist(rows),file.path(out,'real_R_predictions.tsv'),sep='\t');cat('finished',ii,'of',nrow(meta),'\n');flush.console()}
}
