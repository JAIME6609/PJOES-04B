// Native evaluator for the fixed 4-source, 5-sector, 6-period experiment.
// All storage is caller-owned. Input rows follow pack() in model.py.
#include <cmath>
#include <algorithm>
#include <numeric>
using namespace std;
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
static inline double sq(double a){return a*a;}
static inline double pos(double a){return max(a,0.0);}
extern "C" EXPORT double evaluate(const double *z,const double *in,double *x){
 const double *A=in,*D=A+24,*R=D+30,*C=R+24,*L=C+24,*U=L+24,*Q=U+20,*G=Q+5,*B=G+5,*W=B+8;
 const double gw=B[6], reuse=B[7];
 const int order[]={0,3,2,1,4};
 double cc=0,cm=0,sh=0,hh=0,ss=0,qq=0,ql=0,flow=0,gwuse=0,np=0,re=0;
 double eL=0,eB=0,ec=0,eq=0;
 for(int t=0;t<6;t++){
  double v[4][5],pref[4][5],supply[4]={},dem[5],maxc=0,cost=0,dt=0;
  for(int j=0;j<5;j++){
   double d=dem[j]=D[6*j+t],sum=0,w[4],r[4],sr=0,left=d;
   dt+=d;
   for(int s=0;s<4;s++){
    pref[s][j]=max(1e-6,z[(s*5+j)*6+t])*U[5*s+j];
    w[s]=pref[s][j]+1e-9;sum+=w[s];
   }
   for(int s=0;s<4;s++){
    double cap=U[5*s+j]*d;
    v[s][j]=min(cap,d*w[s]/sum); left-=v[s][j];r[s]=pos(cap-v[s][j]);sr+=r[s];
   }
   for(int s=0;s<4;s++){
    if(sr>0 && left>0)v[s][j]+=min(left,sr)*r[s]/sr;
    supply[s]+=v[s][j];
   }
  }
  for(int s=0;s<4;s++)if(supply[s]>A[s*6+t])for(double &a:v[s])a*=A[s*6+t]/supply[s];
  for(int k=0;k<3;k++){
   double df[5],sl[4],sumdf=0,sumsl=0;
   for(int j=0;j<5;j++){double u=0;for(auto &row:v)u+=row[j];sumdf+=(df[j]=pos(dem[j]-u));}
   for(int s=0;s<4;s++)sumsl+=(sl[s]=pos(A[s*6+t]-accumulate(v[s],v[s]+5,0.)));
   if(sumdf<1e-8 || sumsl<1e-8)break;
   for(int j:order){
    if(df[j]<=1e-8)continue;
    double cap[4],w[4],sw=0,sumcap=0,add[4],added=0,res=0;
    for(int s=0;s<4;s++){
     sumcap+=(cap[s]=pos(min(sl[s],U[5*s+j]*dem[j]-v[s][j])));
     sw+=(w[s]=pref[s][j]*cap[s]+1e-12);
    }
    if(sumcap<=1e-8)continue;
    for(int s=0;s<4;s++){added+=(add[s]=min(df[j]*w[s]/sw,cap[s]));res+=pos(cap[s]-add[s]);}
    // Do not allocate the residual deficit beyond the available joint capacity.
    double extra=min(pos(df[j]-added),res);
    for(int s=0;s<4;s++){
     if(res>0)add[s]+=extra*pos(cap[s]-add[s])/res;
     v[s][j]+=add[s];sl[s]-=add[s];
    }
   }
  }
  for(int s=0;s<4;s++){
   double u=accumulate(v[s],v[s]+5,0.);
   if(u>A[s*6+t])for(double &a:v[s])a*=A[s*6+t]/u;
   supply[s]=0.;
  }
  for(int j=0;j<5;j++){
   double u=0,h=0,r=0;for(auto &row:v)u+=row[j];
   if(u>dem[j]){for(auto &row:v)row[j]*=dem[j]/u;u=dem[j];}
   double cv=u/dem[j];
   sh+=pos(1.-cv);ec+=sq(pos(G[j]-cv));
   for(int s=0;s<4;s++){
    double a=v[s][j];int i=6*s+t;
    if(!(a>=-1e-7 && a<=U[5*s+j]*dem[j]+1e-7))return NAN;
    x[(5*s+j)*6+t]=a;cost+=C[i]*a;supply[s]+=a;
    h+=sq(a/max(u,1e-9));r+=R[i]*a;
    if(j==1||j==4){np+=a;if(s==2)re+=a;}
   }
   hh+=(h-0.25)/0.75;
   double ratio=r/max(u,1e-9)/Q[j];eq+=sq(pos(ratio-1));qq+=min(ratio,2.)*max(u,1e-9);flow+=max(u,1e-9);
  }
  for(int s=0;s<4;s++){
   int i=6*s+t;double use=supply[s];
   if(use>A[i]+1e-7)return NAN;
   maxc=max(maxc,C[i]);ss+=min(use/A[i],1.5);
   ql+=min(use/L[i],2.);eL+=sq(pos(use/L[i]-1));
  }
  gwuse+=supply[1];cc+=cost;cm+=maxc*dt;eB+=sq(pos(cost/B[t]-1));
 }
 return W[0]*cc/cm+W[1]*(0.56*sh/30+0.24*hh/30+0.20*ss/24)
  +W[2]*(0.58*qq/flow+0.42*ql/24)/2+W[3]*eL/24+W[4]*eB/6+W[5]*ec/30+W[6]*eq/30
  +W[7]*sq(pos(gwuse/gw-1))+W[8]*sq(pos(1-re/max(np,1e-9)/reuse));
}
