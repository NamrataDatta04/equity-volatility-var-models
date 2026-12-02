/*---------------------------------------------------------------------------
  garch_var_backtest.sas
  SAS version of the core workflow on TSLA daily closes (data/tsla_daily_close.csv):
    1. log returns and normality diagnostics      (PROC UNIVARIATE)
    2. GARCH(1,1) with Student-t errors           (PROC AUTOREG)
    3. in-sample 99% VaR and a Kupiec POF test     (DATA step)
  The Python package (src/volrisk) is the reference implementation and adds the
  out-of-sample rolling backtest. Set &root to the repository folder.
---------------------------------------------------------------------------*/
%let root = .;

proc import datafile="&root/data/tsla_daily_close.csv" out=work.px dbms=csv replace;
  getnames=yes;
run;

data work.ret;
  set work.px;
  r = log(close) - log(lag(close));
  if _n_ > 1;
run;

/* 1. fat tails: skewness, kurtosis, normality tests, 1%/5%/95%/99% quantiles */
proc univariate data=work.ret normal;
  var r;
  output out=work.q pctlpts=1 5 95 99 pctlpre=p_;
run;

/* 2. GARCH(1,1)-t; the conditional variance is written to work.garch */
proc autoreg data=work.ret;
  model r = / garch=(p=1, q=1) dist=t;
  output out=work.garch cev=sigma2;
run;

/* 3. 99% VaR from the standardised t quantile and a Kupiec test */
proc sql noprint;
  select count(*) into :n from work.garch;
quit;

data work.var;
  set work.garch end=last;
  nu = 4.25;                                   /* use the DF estimate printed by PROC AUTOREG */
  q  = tinv(0.01, nu) * sqrt((nu - 2) / nu);
  var99  = -q * sqrt(sigma2);
  breach = (-r > var99);
  retain x 0;
  x + breach;
  if last then do;
    p = 0.01;  phat = x / &n;
    lr = -2 * ((&n - x) * log(1 - p) + x * log(p) - (&n - x) * log(1 - phat) - x * log(phat));
    pvalue = 1 - probchi(lr, 1);
    put "Breaches: " x " of &n days; expected " %sysevalf(&n * 0.01);
    put "Kupiec LR = " lr 8.3 "  p-value = " pvalue 6.4;
  end;
run;
