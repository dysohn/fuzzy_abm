library(dplyr)
library(tidyr)
library(lme4)
library(car)
options(contrasts=c('contr.sum','contr.poly'))
base <- '/Users/assistant/My Drive/Papers/Working/Fuzzy_GroupThink_ABM/out'
data_dir <- file.path(base, 'main', 'data')
out_dir <- file.path(base, 'supplementary', 'LMM', 'tables')
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
d <- read.csv(file.path(data_dir,'results_summary.csv'))
d$condition <- factor(d$inf_mode, levels=c('Control','Mono','Bi'))
d$net_type <- factor(d$net_type)
d$rep <- factor(d$rep)
d$k_c <- as.numeric(scale(d$avg_k_target))
w_min <- 0.03; w_max <- 0.60
d$w_norm <- pmin(pmax((d$mean_w_final - w_min)/(w_max-w_min),0),1)
d$GI <- sqrt((1-d$H_m_final_norm)^2 + (1-d$H_w_final_norm)^2 + (1-d$w_norm)^2)/sqrt(3)
fmtp <- function(p) ifelse(is.na(p),'',ifelse(p<.001,'< .001',sprintf('%.3f',p)))
extract_anova <- function(name, model){
  a <- as.data.frame(car::Anova(model, type=3))
  a$Effect <- rownames(a); rownames(a)<-NULL
  if('Chisq' %in% names(a)){
    data.frame(Model=name, Effect=a$Effect, df=a$Df, Chisq=round(a$Chisq,3), p=fmtp(a[['Pr(>Chisq)']]), check.names=FALSE)
  } else {
    data.frame(Model=name, Effect=a$Effect, df=a$Df, Chisq=NA, p=fmtp(a[['Pr(>F)']]), check.names=FALSE)
  }
}
all_tabs <- list()
ctrl <- d %>% filter(condition=='Control')
for (dv in c('H_m_final_norm','H_w_final_norm','mean_w_final','GI')) {
  f <- as.formula(paste0(dv, ' ~ net_type * k_c + x + (1|rep)'))
  m <- lmer(f, data=ctrl, REML=FALSE, control=lmerControl(optimizer='bobyqa'))
  all_tabs[[paste0('Control_',dv)]] <- extract_anova(paste0('Control: ',dv), m)
}
tab_baseline <- bind_rows(all_tabs)
write.csv(tab_baseline, file.path(out_dir,'Table_S1_baseline_lmm.csv'), row.names=FALSE)
wide <- d %>% filter(condition %in% c('Control','Mono')) %>% select(net_type,avg_k_target,k_c,x,rep,condition,H_m_final_norm,H_w_final_norm,mean_w_final,GI) %>% pivot_wider(names_from=condition, values_from=c(H_m_final_norm,H_w_final_norm,mean_w_final,GI)) %>% mutate(dHm=H_m_final_norm_Mono-H_m_final_norm_Control, dHw=H_w_final_norm_Mono-H_w_final_norm_Control, dMeanW=mean_w_final_Mono-mean_w_final_Control, dGI=GI_Mono-GI_Control)
all_tabs <- list()
for (dv in c('dHm','dHw','dMeanW','dGI')) {
  f <- as.formula(paste0(dv, ' ~ net_type * k_c + x + (1|rep)'))
  m <- lmer(f, data=wide, REML=FALSE, control=lmerControl(optimizer='bobyqa'))
  all_tabs[[dv]] <- extract_anova(paste0('Mono-Control: ',dv), m)
}
tab_delta <- bind_rows(all_tabs)
write.csv(tab_delta, file.path(out_dir,'Table_S2_delta_lmm.csv'), row.names=FALSE)
# compact markdown snippets
writeLines(c('Table S1. Baseline mixed-model tests under control condition.', capture.output(print(tab_baseline, row.names=FALSE))), file.path(out_dir,'Table_S1_baseline_lmm.txt'))
writeLines(c('Table S2. Mixed-model tests for influencer-induced changes (Mono - Control).', capture.output(print(tab_delta, row.names=FALSE))), file.path(out_dir,'Table_S2_delta_lmm.txt'))
cat('Saved LMM tables to ', out_dir, '\n')
