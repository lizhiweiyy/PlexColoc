args<-commandArgs(TRUE);base<-as.matrix(read.table(args[1]));p<-as.integer(args[2]);method<-args[3];dest<-args[4]
suppressPackageStartupMessages(library(coloc));suppressPackageStartupMessages(library(susieR))
R<-matrix(0,p,p);q<-nrow(base)
for(start in seq(1,p,by=q)){idx<-start:min(p,start+q-1);R[idx,idx]<-base[seq_along(idx),seq_along(idx)]}
snp<-paste0('s',seq_len(p));dimnames(R)<-list(snp,snp)
z<-R[,min(10,p)]*12;z2<-R[,min(10,p)]*8
make<-function(z)list(beta=z*.05,varbeta=rep(.05^2,p),type='quant',sdY=1,N=1000,snp=snp,LD=R)
t0<-proc.time()[3]
if(method=='coloc_abf') {ans<-coloc.abf(make(z),make(z2));score<-ans$summary['PP.H4.abf']}
if(method=='coloc_susie') {
 f1<-susie_rss(z=z,R=R,n=1000,L=3,max_iter=100,estimate_residual_variance=FALSE);f1$snp<-snp
 f2<-susie_rss(z=z2,R=R,n=1000,L=3,max_iter=100,estimate_residual_variance=FALSE);f2$snp<-snp
 ans<-coloc.susie(f1,f2);score<-if(is.null(ans$summary))0 else max(ans$summary$PP.H4.abf)
}
if(method=='plex_susie') {
 for(k in c(0,1,2,4)) {
  zz<-if(k==4)z2 else z
  f<-susie_rss(z=zz,R=R,n=1000,L=3,max_iter=100,estimate_residual_variance=FALSE)
  ids<-f$sets$cs_index;if(!length(ids))ids<-which.max(f$lbf)
  adj<-sqrt(999/(zz^2+998));b<-f$alpha*f$mu*sqrt(999);res<-t(vapply(ids,function(l)zz*adj-as.vector(R%*%(colSums(b)-b[l,])),numeric(p)))
  write.table(res,paste0(dest,'_',k,'.tsv'),sep='\t',row.names=FALSE,col.names=FALSE)
  write.table(matrix(.05/adj,nrow(res),p,byrow=TRUE),paste0(dest,'_',k,'_se.tsv'),sep='\t',row.names=FALSE,col.names=FALSE)
 };score<-0
}
write.table(data.frame(compute_seconds=proc.time()[3]-t0,score=score),dest,sep='\t',row.names=FALSE)
