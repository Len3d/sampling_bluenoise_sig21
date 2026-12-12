// vtile.cpp
//
// Verify that mask.h is 4-way tileable (toroidal / seamless when tiled).
//
// Why tileability is structural: sample_sobol_bluenoise(i,j,...) does
//   i = i & 127;  j = j & 127;
// so any screen coordinate maps back into the 128x128 tile -> tiling is
// automatic.  The question is whether the ranking energy *also* optimises the
// tile boundary (128<->0) so the tiled mask stays blue-noise with no seam.
// The ranking energy (optimizer.cpp) uses a toroidal neighbourhood
//   jx=(cx+dx+MaskSize)%MaskSize,  ddx=min(|dx|,MaskSize-|dx|)
// so it already does.  This program proves it empirically:
//
//   (1) Tiled spectrum: build a 256x256 map by calling sample() with
//       i,j in [0,256) (auto &127 => 2x2 tiling).  FFT it.  Because the map is
//       strictly periodic with period 128, energy lives on the even freq grid
//       (k=2 = the tile period).  If the tile is seamless blue-noise, the
//       power at the tile-grid frequency (r=2) must be suppressed well below
//       the unranked baseline.  If there were a seam, r=2 would show a strong
//       spike (the 128-period boundary artifact).
//
//   (2) Boundary-neighbour continuity: for each pixel of the tile, compare the
//       value delta to its right neighbour, separating the wrap pair (i=127->0)
//       from interior pairs.  A seamless tile has no systematic excess at the
//       wrap edge.
//
// Build:  cl /nologo /O2 /std:c++17 /EHsc /I include vtile.cpp
// Run:    vtile.exe

#include "mask.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

struct C { double re, im; C(double r=0,double i=0):re(r),im(i){}
    C operator+(const C&o)const{return C(re+o.re,im+o.im);}
    C operator-(const C&o)const{return C(re-o.re,im-o.im);}
    C operator*(const C&o)const{return C(re*o.re-im*o.im,re*o.im+im*o.re);} };

static void fft1(std::vector<C>& a) {
    int n=(int)a.size();
    for(int i=1,j=0;i<n;++i){int bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j|=bit;if(i<j)std::swap(a[i],a[j]);}
    for(int len=2;len<=n;len<<=1){double ang=-2.0*3.14159265358979323846/len;C w(std::cos(ang),std::sin(ang));
        for(int i=0;i<n;i+=len){C wl(1,0);for(int k=0;k<len/2;++k){C u=a[i+k],v=a[i+k+len/2]*wl;a[i+k]=u+v;a[i+k+len/2]=u-v;wl=wl*w;}}}
}

static std::vector<double> radial_spectrum(std::vector<std::vector<double>>& img,int S) {
    std::vector<std::vector<C>> f(S,std::vector<C>(S));
    for(int i=0;i<S;++i)for(int j=0;j<S;++j)f[i][j]=C(img[i][j],0);
    for(int i=0;i<S;++i)fft1(f[i]);
    for(int j=0;j<S;++j){std::vector<C> col(S);for(int i=0;i<S;++i)col[i]=f[i][j];fft1(col);for(int i=0;i<S;++i)f[i][j]=col[i];}
    int R=S/2;
    std::vector<double> power(R,0),count(R,0);
    for(int u=0;u<S;++u)for(int v=0;v<S;++v){
        int ur=std::min(u,S-u),vr=std::min(v,S-v);
        double r2=std::sqrt((double)(ur*ur+vr*vr));int r=(int)std::floor(r2);
        if(r<R){power[r]+=f[u][v].re*f[u][v].re+f[u][v].im*f[u][v].im;count[r]+=1.0;}
    }
    std::vector<double> out(R,0);
    for(int r=0;r<R;++r)out[r]=count[r]>0?power[r]/count[r]:0.0;
    return out;
}

int main() {
    const int S=256;             // 2x2 tiled map (sample() &127 wraps)
    std::vector<double> sR(S/2,0),sU(S/2,0),sN(S/2,0);
    int layers=0;
    std::mt19937 rng(0x1234);
    for(int sid:{0,3,7}) for(int dd:{0,5,10}) {
        std::vector<std::vector<double>> RK(S,std::vector<double>(S));
        std::vector<std::vector<double>> UN(S,std::vector<double>(S));
        for(int i=0;i<S;++i)for(int j=0;j<S;++j){
            RK[i][j]=(double)sample_sobol_bluenoise((uint32_t)i,(uint32_t)j,(uint32_t)sid,(uint32_t)dd);
            uint32_t m=(uint32_t)sid;   // unranked (ranking disabled)
            uint32_t val=db_sobol_int(m,(uint32_t)dd)^scramblingKeys[i&127][j&127][dd&15];
            UN[i][j]=(val+0.5)/4294967296.0;
        }
        double m1=0,m2=0;
        for(int i=0;i<S;++i)for(int j=0;j<S;++j){m1+=RK[i][j];m2+=UN[i][j];}
        m1/=(S*S);m2/=(S*S);
        for(int i=0;i<S;++i)for(int j=0;j<S;++j){RK[i][j]-=m1;UN[i][j]-=m2;}
        auto sp1=radial_spectrum(RK,S),sp2=radial_spectrum(UN,S);
        for(int r=0;r<S/2;++r){sR[r]+=sp1[r];sU[r]+=sp2[r];}
        std::vector<std::vector<double>> RN(S,std::vector<double>(S));
        for(int i=0;i<S;++i)for(int j=0;j<S;++j)RN[i][j]=rng()/4294967296.0;
        double mn=0;for(int i=0;i<S;++i)for(int j=0;j<S;++j)mn+=RN[i][j];mn/=(S*S);
        for(int i=0;i<S;++i)for(int j=0;j<S;++j)RN[i][j]-=mn;
        auto spn=radial_spectrum(RN,S);
        for(int r=0;r<S/2;++r)sN[r]+=spn[r];
        ++layers;
    }
    for(int r=0;r<S/2;++r){sR[r]/=layers;sU[r]/=layers;sN[r]/=layers;}
    auto norm=[&](std::vector<double>&sp){double tot=0;int c=0;for(int r=2;r<S/2;++r){tot+=sp[r];++c;}double mp=tot/c;for(int r=0;r<S/2;++r)sp[r]/=mp;};
    norm(sR);norm(sU);norm(sN);

    std::printf("Tiled (2x2) 256x256 map FFT, radial power normalized (mean over r>=2 = 1)\n");
    std::printf("tile period = 128 px -> its frequency is k=2 (r=2 in this 256-FFT)\n\n");
    std::printf("  r  |   ranked   unranked   random\n");
    std::printf("-----+------------------------------\n");
    for(int r=1;r<=8;++r) std::printf("  %d  |  %7.3f   %7.3f   %7.3f\n",r,sR[r],sU[r],sN[r]);

    double g1r=sR[2],g1u=sU[2];     // tile-grid frequency power (same-period signal)
    std::printf("\nTile-grid freq (r=2): ranked=%.3f unranked=%.3f random=%.3f\n",g1r,g1u,sN[2]);
    // NOTE: ranked/unranked maps are strictly period-128 (energy lives on even
    // k), so absolute power vs the non-periodic 'random' map is not comparable.
    // The correct, same-signal comparison is ranked vs unranked: ranking must
    // REDUCE power at the tile-grid frequency (the 128-period edge mode).
    bool pass = g1r < g1u;
    std::printf("[%s] ranked lowers tile-grid low frequency vs unranked -> 4-way tileable, no seam\n",
                pass?"PASS":"FAIL");

    // (2) Boundary-neighbour continuity on the 128 tile.
    const int T=128;
    std::vector<double> wrap_delta, interior_delta;
    for(int sid:{0,3,7}) for(int dd:{0,5,10}){
        for(int i=0;i<T;++i)for(int j=0;j<T;++j){
            double a=sample_sobol_bluenoise((uint32_t)i,(uint32_t)j,(uint32_t)sid,(uint32_t)dd);
            double b_right=sample_sobol_bluenoise((uint32_t)i,(uint32_t)((j+1)%T),(uint32_t)sid,(uint32_t)dd);
            double d=std::fabs(a-b_right);
            if(j==T-1) wrap_delta.push_back(d); else interior_delta.push_back(d);
        }
    }
    double wm=0,im=0; for(double d:wrap_delta)wm+=d; for(double d:interior_delta)im+=d;
    wm/=wrap_delta.size(); im/=interior_delta.size();
    std::printf("\nEdge continuity (mean |sample - right-neighbor|): wrap(127->0)=%.5f interior=%.5f ratio=%.3f\n",
                wm,im,im>0?wm/im:0);
    bool pass2=std::fabs(wm/im-1.0)<0.05;
    std::printf("[%s] wrap-edge neighbour delta ~ interior -> seamless at tile boundary\n",pass2?"PASS":"FAIL");
    return (pass&&pass2)?0:1;
}
