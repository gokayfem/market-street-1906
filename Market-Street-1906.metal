// MARKET STREET, 1906    /    A Trip Down Market Street Before the Fire
// Miles Brothers. Photographed by Harry Miles. Source scan courtesy of Prelinger Archives.
// https://archive.org/details/MarketStreet19064KScan20181016
// One Metal source. Compile three times with MARKET_STAGE set to 1, 2 or 3.
// 1 = scan survey and monochrome restoration (restore.metal)
// 2 = additional restoration and interpretive color (edition.metal)
// 3 = fixed scan aperture and final color master side by side (compare.metal)
// As with all Metal kernels, a host must supply textures, constants and dispatches.
// The two tagged data blocks at the end are the exact text inputs to the color host.
#ifndef MARKET_STAGE
#define MARKET_STAGE 1
#endif
#if MARKET_STAGE == 1
#include <metal_stdlib>
using namespace metal;
// Absolute source frame numbers are zero based. The repeating triplet is A A B.
kernel void timeline(device int *indices [[buffer(0)]], constant int &first [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    indices[i] = first + int(i/2)*3 + 2*int(i%2);
}

typedef texture2d<float,access::sample> Field;
typedef texture2d<float,access::write> Target;
typedef texture2d<uint,access::read> Raw;
constexpr sampler smp(coord::pixel, address::clamp_to_edge, filter::linear);
constexpr sampler pt(coord::pixel, address::clamp_to_edge, filter::nearest);
#define P uint2 p [[thread_position_in_grid]]
#define T(n) [[texture(n)]]
#define B(n) [[buffer(n)]]
constant int2 origin(464,368);
constant float2 centre(1664,1280);
float yRaw(Raw t,int2 p){return (float(t.read(uint2(p+origin)).r)-64.f)/876.f;}
float Y(Field a,float2 x){return a.sample(smp,x).x;}
float sq(float v){return v*v;}
float norm2(float2 v){return dot(v,v);}
float2 turn(float2 v){return float2(-v.y,v.x);}
kernel void halfScan(Raw r T(0),Target a T(1),P){
    int2 q=int2(p)*2;
    float y=yRaw(r,q)+yRaw(r,q+int2(1,0))+yRaw(r,q+int2(0,1))+yRaw(r,q+1);
    a.write(float4(y*.25f),p);
}
kernel void reduce2(Field a T(0),Target b T(1),P) {
    float2 q=float2(p)*2.f+1.f;
    // Feed a low-aliased image to the next level.
    b.write((a.sample(smp,q-.75f)+a.sample(smp,q+.75f)+a.sample(smp,q+float2(-.75,.75))+a.sample(smp,q+float2(.75,-.75)))*.25f,p);
}

// Overlapping blocks. Motion in pixels of this level, centres 4 apart.
// Fit local offset as well as translation. The prior breaks ties in flat areas.
float patch(Field a,Field b,float2 x,float2 v,float limit){
    float sum=0, s2=0;
    for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
        float2 z=x+float2(i,j)*1.75f;
        float r=clamp(Y(b,z+v)-Y(a,z),-limit,limit);
        sum+=r; s2+=r*r;
    }
    return max(0.f,s2*.04f-.78f*sq(sum*.04f));
}
kernel void matchBlocks(Field a T(0),Field b T(1),Field prior T(2),Target dst T(3),constant int &level B(0),P){
    float2 x=(float2(p)+.5f)*4.f;
    bool coarse=level==6;
    float2 pred=coarse?float2(0):prior.sample(smp,x/8.f).xy*2.f;
    float2 v=pred;
    float best=patch(a,b,x,v,.13f);
    if(!coarse){
        // Also test the four distinct parents; interpolating two motions across an edge can be very wrong.
        float2 tl=floor(x/8.f-.5f)+.5f;
        for(int k=0;k<4;k++){
            float2 q=prior.sample(pt,tl+float2(k%2,k/2)).xy*2.f;
            float e=patch(a,b,x,q,.13f)+.000033f;
            if(e<best){best=e;v=q;}
        }
    }
    int R=coarse?5:(level>=3?2:1);
    float2 seed=v;
    for(int j=-R;j<=R;j++)for(int i=-R;i<=R;i++){
        float2 off=float2(i,j);
        float2 q=seed+off;
        float e=patch(a,b,x,q,.13f)+(coarse?.000006f:.000038f)*norm2(off);
        if(e<best){best=e;v=q;}
    }
    // Robust subpixel translation. Symmetric derivatives and ridge prior along weak eigenvectors.
    float qual=0.f;
    for(int it=0;it<2;it++){
        float3 H=0.f;float2 g=0.f,gd=0.f;float rsum=0.f,wt=0.f;
        for(int j=-3;j<=3;j++)for(int i=-3;i<=3;i++){
            float2 z=x+float2(i,j)*1.25f;
            float r=Y(b,z+v)-Y(a,z);
            float2 u=float2(.875f,0);
            float2 da=float2(Y(a,z+u)-Y(a,z-u),Y(a,z+u.yx)-Y(a,z-u.yx));
            float2 db=float2(Y(b,z+v+u)-Y(b,z+v-u),Y(b,z+v+u.yx)-Y(b,z+v-u.yx));
            float2 D=(da+db)/3.5f;
            float w=1.f/(1.f+110.f*r*r+.055f*float(i*i+j*j));
            H+=w*D.xxy*D.xyy;g+=w*D*r;
            rsum+=w*r;gd+=D*w;wt+=w;
        }
        H-=.9f*gd.xxy*gd.xyy/wt; g-=.9f*gd*rsum/wt;
        qual=(H.x*H.z-H.y*H.y)/max(H.x+H.z,1.e-6f);
        float ridge=level==1?.008f:.0017f;
        H.xz+=ridge;
        float det=max(H.x*H.z-H.y*H.y,1.e-9f);
        v-=clamp((H.zx*g-H.y*g.yx)/det,-.72f,.72f);
    }
    dst.write(float4(v,sqrt(best),max(0.f,qual)),p);
}
// Camera estimate from the interior of the image. Fit a small similarity model by
// iterated reweighting. Scale is a nuisance parameter for a forward-moving car.
struct Metric {
    float4 move;       // dx,dy,radial and roll displacements at 1200 scan pixels
    float4 light;      // delta at .42, delta slope, residual, confidence
    float4 stats;      // mean, SD, dark & bright fractions
    float4 corr;       // final sampling offsets, roll and confidence
    float4 grade;      // luma delta & slope
};
kernel void survey(Field f T(0),Field a T(1),Field b T(2),device Metric *m B(0),constant int &idx B(1),uint tid [[thread_position_in_grid]]){
    float4 fit=0,stats=0;float2 lum=0;
    float conf=0,err=0;
    for(int iter=0;iter<7;iter++){
        float4 c=0, h=0, l=0; float2 u=0;float ss=0;
        for(int k=int(tid);k<48*36;k+=32){
            float2 x=(float2(k%48,k/48)+.5f)*float2(60,60)+float2(224,200);
            float4 sample=f.sample(smp,x/16.f);
            float2 v=sample.xy*4.f;
            float2 z=(x-centre)/1200.f;
            float2 r=v-fit.xy-z*fit.z-turn(z)*fit.w;
            float tol=iter==0?80.f:(iter==1?14.f:(iter==2?6.f:(iter==3?3.5f:2.2f)));
            float w=1.f/(1.f+norm2(r)/sq(tol));
            w*=1.f/(1.f+sq(sample.z/.04f))*(.08f+.92f*smoothstep(.0003f,.0025f,sample.w));
            c+=float4(v,dot(z,v),dot(turn(z),v))*w;
            h+=float4(1.f,norm2(z),z)*w;
            float y=Y(a,x/8.f),delta=Y(b,(x+v)/8.f)-y;
            if(iter==0)stats+=float4(y,y*y,y<.12f?1.f:0.f,y>.85f?1.f:0.f);
            float t=y-.42f, d=delta-lum.x-lum.y*t;
            float q=1.f/(1.f+sq(d/(iter==0?.075f:.025f))+sq(sample.z/.07f));
            l+=q*float4(1,t,t*t,delta); u+=q*float2(t*delta,abs(d)); ss+=w*length(r);
        }
        c=simd_sum(c); h=simd_sum(h); l=simd_sum(l);u=simd_sum(u);
        float2 z0=h.zw/max(h.x,.01f), vel=c.xy/max(h.x,.01f);
        fit.zw=clamp((c.zw-h.x*float2(dot(z0,vel),dot(turn(z0),vel)))/max(1.f,h.y-h.x*norm2(z0)),-25.f,25.f);
        fit.xy=vel-fit.z*z0-fit.w*turn(z0);
        lum.y=clamp((u.x-l.y*l.w/l.x)/(l.z-l.y*l.y/l.x+.6f),-.17f,.17f);
        lum.x=(l.w-lum.y*l.y)/l.x;
        conf=h.x/1728.f;err=u.y/l.x;
    }
    stats=simd_sum(stats)/1728.f;
    stats.y=sqrt(max(0.f,stats.y-sq(stats.x)));
    if(tid==0){
        m[idx].move=fit;m[idx].light=float4(lum,err,conf);m[idx].stats=stats;
    }
}
// Integrate relative measurements in both directions. Symmetric support respects
// constant velocities. Only local departures from the smooth path are removed.
kernel void pathFilter(device Metric *m B(0),constant int &count B(1),uint i [[thread_position_in_grid]]){
    int n=int(i);float4 correction=0; float2 change=0;float weight=1;
    float trust=1;
    for(int dir=-1;dir<=1;dir+=2){
        float4 d=0; float2 light=0;
        for(int j=1;j<=9;j++){
            int t=n+dir*j, k=min(t,n+dir*(j-1));
            if(t<0||t>=count)break;
            float4 v=m[k].move, lv=m[k].light;
            d+=float(dir)*v;
            light+=float(dir)*lv.xy;
            float w=exp(-.5f*sq(float(j)/3.15f));
            weight+=w;correction+=d*w;change+=light*w;
            trust=min(trust,1.f-smoothstep(35.f,110.f,length(v.xy)));
        }
    }
    // Output samples the inverse path. Reject rapid turntable motion.
    correction*=-1.f/weight;
    change/=weight;
    float2 shift=clamp(correction.xy,-29.f,29.f)*trust;
    float roll=clamp(correction.w,-6.f,6.f)*trust;
    m[n].corr=float4(shift,roll,trust);
    m[n].grade=float4(clamp(change,float2(-.07,-.09),float2(.07,.09))*.93f,0,0);
}

// Column estimates in overlapping 256-line bands. The line must stand out
// on BOTH sides. Edges, even a plumb wall, have little signed support.
kernel void columns(Raw a T(0),Target bands T(1),P){
    int x=int(p.x);float hi=0,lo=0,w=0;
    for(int j=-128;j<128;j++){
        int2 z=int2(x,clamp(int(p.y)*96+48+j,0,2559));
        float u=yRaw(a,z),l=yRaw(a,z-int2(3,0)),r=yRaw(a,z+int2(3,0));
        float q=(1.f-abs(float(j))/160.f)/(1.f+sq((l-r)/.115f));
        float d=u-.5f*(l+r);
        hi+=q*clamp(d,-.19f,.19f);
        lo+=q*clamp(.5f*(abs(l-r)),0.f,.2f);
        w+=q;
    }
    hi/=w;lo/=w;
    float e=smoothstep(.009f+.22f*lo,.026f+.25f*lo,abs(hi));
    bands.write(float4(hi*e,0,0,0),p);
}
kernel void prepare(Raw a T(0),Field bands T(1),Target dst T(2),device const Metric*m B(0),constant int &i B(1),P){
    float2 x=float2(p)+.5f;
    int2 z=int2(p);
    float u=yRaw(a,z);
    float line=Y(bands,float2(x.x,x.y/96.f));
    if(abs(line)>.002f){
        float2 t=float2(x.x,x.y/96.f);
        // A real line produces opposite-sign echoes at the measuring flanks.
        float echo=max(abs(Y(bands,t+float2(3,0))),abs(Y(bands,t-float2(3,0))));
        float response=smoothstep(.58f,1.08f,abs(line)/max(echo,.001f));
        float l=yRaw(a,z-int2(3,0)),r=yRaw(a,z+int2(3,0));
        float along=.5f*(l+r);
        float trust=1.f/(1.f+sq((l-r)/.18f));
        float ref=mix(u-line,along,trust*.91f);
        u=mix(u,ref,response*smoothstep(.002f,.024f,abs(line)));
    }
    float2 c=m[i].grade.xy;
    dst.write(float4(u+c.x+(u-.42f)*c.y),p);
}

// Confidence in transporting an observation to an adjacent exposure.
// Test round trip, neighbourhood disagreement, and boundaries independently.
kernel void verifyFlow(Field f T(0),Field back T(1),Field a T(2),Field b T(3),Target out T(4),P){
    float2 x=float2(p)+.5f;
    float4 motion=f.sample(smp,x/4.f);
    float2 v=motion.xy;
    float2 q=x+v;
    float2 rev=back.sample(smp,q/4.f).xy;
    float support=saturate(min(min(q.x-2.f,q.y-2.f),min(1662.f-q.x,1278.f-q.y))*.25f);
    float w=support/(1.f+.25f*norm2(v+rev)+sq(motion.z/.070f));
    float mse=0;
    for(int k=-1;k<=1;k++)for(int j=-1;j<=1;j++){
        float2 off=float2(k,j)*2.25f;
        float err=Y(a,(x+off)*.5f)-Y(b,(q+off)*.5f);
        mse+=min(.012f,err*err);
    }
    float rel=w/(1.f+mse*51.f);
    out.write(float4(v*2.f,rel,w),p);
}
float4 transport(Field flow,Field next,Field image,Field farther,float2 x){
    float4 v=flow.sample(smp,x*.5f);
    float2 y=x+v.xy;
    float4 u=next.sample(smp,y*.5f);
    return float4(Y(image,y),Y(farther,y+u.xy),v.z,v.z*u.z);
}
// Two-sided estimator. The centre is never recursively fed back.
// An ordinary mismatch cannot authorise replacement. A narrow impulse
// also needs two agreeing witnesses and a spatial outlier.
kernel void repair(Field minus2 T(0),Field minus1 T(1),Field a T(2),Field plus1 T(3),Field plus2 T(4),
                   Field left2 T(5),Field left T(6),Field right T(7),Field right2 T(8),
                   Target dst T(9),Target debug T(10),constant int2 &bounds B(0),P){
    float2 x=float2(p)+.5f;
    float c=Y(a,x);
    float4 l=transport(left,left2,minus1,minus2,x);
    float4 r=transport(right,right2,plus1,plus2,x);
    if(bounds.x<2)l.w=0;
    if(bounds.y<2)r.w=0;
    if(bounds.x<1)l.z=0;
    if(bounds.y<1)r.z=0;
    float4 v=float4(l.xy,r.xy);
    float4 weights=float4(l.zw,r.zw)*float4(1.42,1.15,1.42,1.15);
    float2 o=float2(.85f,.85f);
    float local=.25f*(Y(a,x+o)+Y(a,x-o)+Y(a,x+o*float2(-1,1))+Y(a,x-o*float2(-1,1)));
    float grain=.016f+.039f*smoothstep(.08f,.62f,c);
    float4 dev=(v-mix(local,c,.33f))/(grain*2.1f+.016f);
    weights/=1.f+dev*dev*dev*dev;
    float normal=(c+dot(v,weights))/(1.f+dot(weights,float4(1)));
    // Test a temporal outlier against diameters through it. A gouge often
    // breaks flow itself. Pick the narrowest supported crossing and fall
    // back to the flanks, never warp a distant object onto the scratch.
    float mid=.5f*(l.x+r.x);
    float diff=c-mid;
    float peak=abs(diff);
    float t=0.f;
    float fixed=normal;
    if(peak>.050f){
        float dir=sign(diff);
        float agree=1.f-smoothstep(.043f,.14f,abs(l.x-r.x));
        float consistent=smoothstep(.11f,.46f,min(l.z,r.z));
        float closeness=min(dir*(c-l.x),dir*(c-r.x));
        float best=0.f,estimate=normal;
        float radius[3]={2.75f,5.5f,10.5f};
        float2 directions[4]={float2(1,0),float2(0,1),float2(.707,.707),float2(-.707,.707)};
        for(int k=0;k<3;k++){
            float evidence=0,flankSum=0,total=0;
            for(int j=0;j<4;j++){
                float2 v0=radius[k]*directions[j];
                float lo=Y(a,x-v0),hi=Y(a,x+v0);
                float elev=min((c-lo)*dir,(c-hi)*dir);
                float stepCost=smoothstep(.038f+.009f*k,.10f+.017f*k,elev);
                float w=stepCost/(1.f+sq((hi-lo)/.064f));
                evidence+=stepCost;flankSum+=w*.5f*(lo+hi);total+=w;
            }
            float around=flankSum/max(.0001f,total);
            float temporal=smoothstep(.034f,.103f,closeness);
            float support=smoothstep(.62f,2.6f,evidence)*smoothstep(.13f,1.05f,total);
            float narrow=smoothstep(.11f,.205f,peak)*smoothstep(1.1f,2.85f,evidence)*temporal;
            float candidate=max(support*temporal*mix(.65f,1.f,agree),narrow);
            // A narrow, moving rim can satisfy temporal tests alone. With
            // uncertain flow, require isolation in all four directions,
            // or a density well outside the usual range of the positive.
            float extreme=max(1.f-smoothstep(.068f,.12f,c),smoothstep(.82f,.93f,c));
            float isolated=smoothstep(2.90f,3.94f,evidence);
            candidate*=max(max(extreme,isolated),consistent*agree);
            float edge=abs(around-mid);
            candidate*=mix(1.f,.20f+.8f*agree*max(consistent,1.f-smoothstep(.035f,.1f,edge)),float(k)*.40f);
            float replacement=mix(around,mid,agree*max(consistent,1.f-smoothstep(.025f,.094f,edge)));
            // With unsupported motion do not turn grain into a pinhole.
            float uncorroborated=.028f+1.38f*abs(c-local);
            float allowed=mix(uncorroborated,1.f,max(consistent*agree,isolated));
            replacement=normal+clamp(replacement-normal,-allowed,allowed);
            if(candidate>best){best=candidate;estimate=replacement;}
        }
        float outlier=smoothstep(.114f,.19f,peak)*agree*consistent;
        if(outlier>best){best=outlier;estimate=mid;}
        if(min(bounds.x,bounds.y)>0)t=saturate(best*1.18f);
        fixed=mix(normal,estimate,t);
    }
    dst.write(float4(fixed),p);
    debug.write(float4(l.z,r.z,t,saturate(.25f*dot(weights,float4(1)))),p);
}

// Variance-guided fine grain suppression. Keep original density texture.
kernel void spatial(Field a T(0),Target dst T(1),P){
    float2 x=float2(p)+.5f;
    float c=Y(a,x);
    float m=0,m2=0,w=0;
    for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
        float z=Y(a,x+float2(i,j));
        float q=1.f/(1.f+.37f*float(i*i+j*j));
        m+=q*z;m2+=q*z*z;w+=q;
    }
    m/=w;float variance=max(m2/w-m*m,0.f);
    float noise=.0135f+.023f*smoothstep(.09f,.60f,m);
    float t=1.f-smoothstep(.5f,3.3f,variance/sq(noise));
    float fine=mix(c,m,.33f+.50f*t);
    dst.write(float4(fine),p);
}
// Tone curve for a positive print. The source is already a display-referred
// transfer. Keep density work in that signal and limit excursions in the toe.
float printTone(float v){
    float x=(v-.105f)*1.38f;
    x=.5f*(x+sqrt(x*x+.0052f))+.019f;
    float d=max(0.f,x-.682f);
    return min(x,.682f)+d/sqrt(1.f+sq(d/.311f));
}
// A second shrinkage band suppresses low-frequency clumping on sky and
// masonry. Estimate support over ~14 scan pixels at half resolution.
kernel void structure(Field a T(0),Target out T(1),P){
    float2 x=float2(p)+.5f;
    float m=0,m2=0;
    for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
        float z=Y(a,x+float2(i,j)*1.6f);
        m+=z;m2+=z*z;
    }
    m*=.04f;
    float v=max(0.f,m2*.04f-m*m);
    float noise=.0065f+.010f*smoothstep(.09f,.60f,m);
    float keep=smoothstep(.55f,4.f,v/sq(noise));
    out.write(float4(m,keep,0,0),p);
}
kernel void resolve(Field a T(0),Field low T(1),Field medium T(2),Field broad T(3),Target out T(4),Field band T(5),P){
    float2 x=float2(p)+.5f;
    float c=Y(a,x);
    float s=Y(low,x*.5f),m=Y(medium,x*.125f),b=Y(broad,x/64.f);
    float2 st=band.sample(smp,x*.5f).xy;
    float edge=st.y;
    float base=mix(c,st.x,.46f*(1.f-edge));
    float detail=edge*(.38f*(c-s)+.36f*(s-m));
    detail=detail/(1.f+abs(detail)*17.f);
    float contrast=clamp(.166f*(m-b),-.024f,.026f);
    float tone=printTone(base+detail+contrast);
    out.write(float4(tone),p);
}
float3 kern(float x){
    float3 t=float3(x-2,x-1,x);
    float3 z=M_PI_F*t;
    return select(sin(z)*sin(z/3.f)*3.f/max(z*z,float3(1.e-10f)),float3(1),abs(t)<.0001f);
}
float lanczos(Field a,float2 pos){
    float2 q=floor(pos-.5f)+.5f;
    float2 f=pos-q;
    float3 l=kern(-f.x),r=kern(f.x-1),u=kern(-f.y),b=kern(f.y-1);
    float wx[6]={l.x,l.y,l.z,r.z,r.y,r.x};
    float wy[6]={u.x,u.y,u.z,b.z,b.y,b.x};
    float sum=0;
    for(int j=0;j<6;j++){
        float row=0;for(int i=0;i<6;i++)row+=wx[i]*a.sample(pt,q+float2(i-2,j-2)).x;
        sum+=wy[j]*row;
    }
    return sum/(dot(l+r,float3(1))*dot(u+b,float3(1)));
}
float2 backproject(float2 uv,float4 corr){
    float2 z=(uv-.5f)*float2(3168,2376)-float2(0,12);
    return centre+z+corr.xy+turn(z)*corr.z/1200.f;
}
kernel void master(Field graded T(0),Target display T(1),device ushort *out B(0),device const Metric *m B(1),device atomic_uint*bad B(2),constant int &i B(3),P){
    float2 pos=backproject((float2(p)+.5f)/float2(2880,2160),m[i].corr);
    float y=lanczos(graded,pos);
    if(!isfinite(y))atomic_fetch_add_explicit(bad,1,memory_order_relaxed);
    y=saturate(y);
    display.write(float4(y),p);
    uint k=p.y*2880+p.x;
    out[k]=ushort(round(64.f+876.f*y))<<6;
    out[k+2880*2160]=32768;
}
kernel void delivery(Field a T(0),device uchar*o B(0),P){
    float y=Y(a,float2(p)*2.f+1.f);
    uint k=p.y*1440+p.x;
    o[k]=uchar(round(16.f+219.f*saturate(y)));
    if(k<1440*540)o[k+1440*1080]=128;
}
// Same 4:3 aperture, same exposure number. No registration or density
// correction on the left. 3x3 subpixel integration for the comparison.
kernel void compare(Raw raw T(0),Field display T(1),device uchar*o B(0),P){
    bool before=p.x<1280;
    float2 uv=(float2(p.x%1280,p.y)+.5f)/float2(1280,960);
    float y=0;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        float2 s=uv+float2(i,j)/float2(3840,2880);
        y+=before?yRaw(raw,int2(backproject(s,float4(0)))):Y(display,s*float2(2880,2160));
    }
    uint k=p.y*2560+p.x;
    o[k]=uchar(round(16.f+219.f*saturate(y/9.f)));
    if(k<2560*480)o[k+2560*960]=128;
}
kernel void proof(Field a T(0),device uchar*o B(0),constant int*args B(1),P){
    float2 t=float2(args[0],args[1])+(float2(p)+.5f)*args[3];
    float4 y=a.sample(smp,t);
    o[p.y*args[2]+p.x]=uchar(round(saturate(y[args[4]])*255.f));
}

// Wider flakes can capture the motion vector. Look for an alternative
// displacement in the undamaged surround, scored away from the defect.
float2 donor(Field a,Field b,Field flow,float2 x,float radius){
    float minimum=1.e6f, value=0;
    float2 offsets[5]={float2(0),float2(-1,0),float2(1,0),float2(0,-1),float2(0,1)};
    for(int j=0;j<5;j++){
        float2 v=flow.sample(smp,.5f*(x+offsets[j]*radius*1.58f)).xy;
        float cost=0;
        for(int k=0;k<8;k++){
            float2 d=offsets[1+k%4];
            if(k>=4)d=(d+turn(d))*.707f;
            float2 z=x+radius*d;
            cost+=min(.16f,abs(Y(a,z)-Y(b,z+v)));
        }
        if(cost<minimum){minimum=cost;value=Y(b,x+v);}
    }
    return float2(value,minimum*.125f);
}
kernel void flakes(Field a T(0),Field fixed T(1),Field left T(2),Field right T(3),
                   Field l T(4),Field r T(5),Target b T(6),constant int2& bounds B(0),P){
    float2 x=float2(p)+.5f;
    float y=Y(fixed,x), v=Y(a,x);
    float s=v>.52f?1.f:-1.f;
    float2 q=float2(1.45f,0.f);
    float avg=.25f*(Y(a,x+q)+Y(a,x-q)+Y(a,x+q.yx)+Y(a,x-q.yx));
    if((v<.155f||v>.765f||abs(v-avg)>.115f)&&min(bounds.x,bounds.y)>0){
        float span=0.f,radius=0.f,surround=0;
        float2 d[4]={float2(1,0),float2(.707,.707),float2(0,1),float2(.707,-.707)};
        for(int j=0;j<3;j++){
            float rad=j==0?7.f:(j==1?18.f:32.f);
            float n=0,m=0;
            for(int k=0;k<4;k++){
                float low=Y(a,x+rad*d[k]),high=Y(a,x-rad*d[k]);
                n+=smoothstep(.045f,.115f,(v-low)*s)+smoothstep(.045f,.115f,(v-high)*s);
                m+=low+high;
            }
            if(n>span+.22f){span=n;radius=rad;surround=m*.125f;}
        }
        if(span>4.35f){
            float2 u=donor(a,l,left,x,radius), w=donor(a,r,right,x,radius);
            float photometric=smoothstep(.065f,.134f,min((v-u.x)*s,(v-w.x)*s));
            float agree=1.f-smoothstep(.045f,.13f,abs(u.x-w.x));
            // A bright grain on a moving shirt is not evidence of a
            // large white flake. Require a coherent density excursion.
            float core=mix(avg,v,.18f);
            float extreme=max(1.f-smoothstep(.058f,.099f,core),smoothstep(.865f,.94f,core));
            float flat=1.f-smoothstep(.047f,.095f,max(u.y,w.y));
            float centreTrust=min(left.sample(smp,x*.5f).z,right.sample(smp,x*.5f).z);
            float roundtrip=smoothstep(.18f,.62f,centreTrust);
            float impulse=smoothstep(.079f,.162f,(v-avg)*s);
            float evidence=max(agree*flat*max(roundtrip,impulse),extreme*mix(.28f,1.f,max(impulse,flat)));
            // Limit any proposed excursion away from its own neighbours.
            // A narrow signal on a much wider feature must be corroborated.
            float near=mix(1.f,smoothstep(5.68f,7.84f,span),smoothstep(7.f,18.f,radius));
            evidence*=near;
            float t=smoothstep(4.5f,7.45f,span)*photometric*evidence;
            float replacement=mix(surround,.5f*(u.x+w.x),max(flat,agree));
            float cap=max(.022f,abs(v-avg)*1.16f);
            float safe=max(max(extreme,roundtrip*agree*flat),impulse*flat);
            float travel=mix(cap,1.f,safe);
            y+=t*clamp(replacement-y,-travel,travel);
        }
    }
    b.write(float4(y),p);
}

// Three damaged exposures at the tail. Manually traced corridors on the
// half-size, unregistered positive. No shape or intensity is painted.
// Interpolate through a tear along its normal, feathering to measured density.
float strip(float t,float mid,float r){return 1.f-smoothstep(.66f,1.f,abs(t-mid)/r);}
void traceLine(float2 x,float2 a,float2 b,float r,thread float4 &closest,thread float& side){
    float2 d=b-a;
    float2 z=x-a-d*saturate(dot(x-a,d)/dot(d,d));
    float score=length(z)/r;
    if(score<closest.x){closest=float4(score,turn(normalize(d)),r);side=dot(z,closest.yz);}
}
#define LINE(ax,ay,bx,by,r) traceLine(q,float2(ax,ay),float2(bx,by),r*1.32f,best,side)
kernel void tears(Field image T(0),Target dst T(1),Field l T(2),Field r T(3), Field prev T(4),Field next T(5),constant int& frame B(0),P){
    float2 x=float2(p)+.5f;
    float2 q=(x-float2(64,80))*.5f;
    float4 best=float4(2,0,0,0); float side=0;
    if(frame==16896){
        LINE(22,891,114,861,6);LINE(114,861,201,841,6);LINE(379,915,450,916,12);
        LINE(542,1025,720,1057,8);LINE(526,1070,589,1072,6);
        LINE(172,1010,334,1069,5);LINE(334,1069,488,1123,8);
        LINE(488,1123,554,1128,10);LINE(554,1128,594,1142,8);
        LINE(400,1190,545,1185,6);LINE(653,1120,819,1162,7);
        LINE(756,1092,810,1107,6);LINE(810,1015,856,1029,5);
    }
    if(frame==16898){
        LINE(0,50,152,133,10);LINE(152,133,268,175,8);LINE(268,175,353,212,9);
        LINE(295,218,350,207,13);LINE(350,207,440,197,13);
        LINE(311,80,337,148,7);LINE(337,148,467,219,8);LINE(467,219,580,262,9);
        LINE(332,226,425,301,5);LINE(425,301,517,392,6);LINE(517,392,655,492,6);
        LINE(4,199,100,270,5);LINE(100,270,210,347,5);
        LINE(210,347,334,427,6);LINE(334,427,445,511,6);LINE(445,511,519,573,9);
        LINE(519,573,553,615,6);LINE(553,615,602,689,6);LINE(602,689,645,764,6);
        LINE(645,764,679,842,7);LINE(679,842,708,925,7);LINE(708,925,728,997,8);
        LINE(728,997,746,1075,8);LINE(1267,467,1302,523,5);LINE(1302,523,1322,578,6);
        LINE(1322,578,1335,643,8);LINE(0,777,88,874,5);LINE(88,874,155,984,6);
        LINE(155,984,191,1070,5);LINE(209,406,301,468,5);
        LINE(777,995,814,1087,8);LINE(814,1087,839,1199,7);
        LINE(704,155,903,304,7);LINE(107,694,176,723,5);
    }
    if(frame==16899){
        LINE(1184,0,1176,161,6);LINE(1176,161,1155,250,6);
        LINE(1155,250,1130,333,6);LINE(1130,333,1111,363,6);
        LINE(1111,363,1042,417,6);LINE(1042,417,994,443,5);
        LINE(1116,541,1086,576,5);LINE(1086,576,1016,617,6);LINE(1016,617,918,652,5);
        LINE(740,244,710,297,6);LINE(710,297,589,328,6);LINE(559,830,694,810,5);
        LINE(694,810,805,718,5);LINE(1265,157,1305,96,5);
        LINE(1305,96,1318,0,5);LINE(830,280,870,268,7);LINE(870,268,942,221,6);
        LINE(190,370,317,399,5);LINE(68,176,64,128,5);LINE(64,128,32,0,5);
    }
    float c=Y(image,x);
    if(best.x<1.f){
        float2 n=best.yz;
        float R=2.f*best.w;
        float2 d=turn(n);
        float left=R-2.f*side,right=R+2.f*side;
        // Both endpoints must lie off the centre of the damage strip.
        float2 u=x+n*left,w=x-n*right;
        float lo=.5f*(Y(image,w-d)+Y(image,w+d));
        float hi=.5f*(Y(image,u-d)+Y(image,u+d));
        float weight=1.f-smoothstep(.66f,1.f,best.x);
        float prediction=mix(lo,hi,saturate(right/(2.f*R)));
        float2 earlier=donor(image,prev,l,x,R*1.45f);
        float2 later=donor(image,next,r,x,R*1.45f);
        float peak=max(c-max(lo,hi),min(lo,hi)-c);
        float temporal=.5f*(earlier.x+later.x);
        float shared=1.f-smoothstep(.03f,.094f,abs(earlier.x-later.x));
        float still=1.f-smoothstep(.022f,.075f,max(earlier.y,later.y));
        float reliable=shared*still;
        float anomaly=smoothstep(.025f,.084f,peak);
        float conflict=smoothstep(.025f,.084f,abs(c-temporal));
        float spatial=(1.f-smoothstep(.03f,.16f,abs(lo-hi)))*anomaly;
        float alpha=max(mix(.3f*anomaly,spatial,.79f),conflict*reliable);
        float background=mix(prediction,temporal,max(reliable,shared*.72f));
        c=mix(c,background,weight*alpha);
    }
    // The widest arc runs along a sleeve. At the bottom the tear itself
    // becomes a better patch match than either neighbour. Sample across it.
    if(frame==16898 && q.y>645.f && q.y<1085.f && q.x>500.f && q.x<775.f){
        float2 z=x-float2(1144,1368);
        float2 arc[11]={float2(72,0),float2(138,91),float2(191,178),float2(247,284),
          float2(293,395),float2(331,497),float2(363,599),float2(381,681),
          float2(395,755),float2(406,815),float2(412,868)};
        for(int k=0;k<10;k++){
            float2 A=arc[k],D=arc[k+1]-A;
            float h=(z.y-A.y)/D.y;
            if(h<0.f||h>=1.f)continue;
            float u=A.x+h*D.x-z.x;
            float w=14.f+5.f*smoothstep(530.f,770.f,z.y);
            float2 center=x+float2(u,0);
            float lo=0,hi=0;
            for(int m=-2;m<=2;m++){
                lo+=Y(image,center+float2(-w-abs(m),m))*.2f;
                hi+=Y(image,center+float2(w+abs(m),m))*.2f;
            }
            float ref=mix(lo,hi,smoothstep(-w,w,-u));
            float confidence=1.f-smoothstep(.52f*w,w,abs(u));
            c=mix(c,ref,confidence*smoothstep(.01f,.065f,c-ref));
        }
    }
    // Brief dark rectangular mark at the left of the road. The rail is
    // diagonal. Pick a donor whose local texture matches on both sides
    // of the mark to avoid breaking the rail in the repaired area.
    if(frame==12599||frame==12600){
        bool first=frame==12599;
        float centreX=first?mix(106.f,101.f,q.y/1200.f):mix(81.f,80.f,q.y/1200.f);
        float radius=first?11.f:14.f;
        float2 n=float2(1,0);
        float offset=q.x-centreX;
        float strength=smoothstep(first?366.f:460.f,first?410.f:515.f,q.y);
        if(!first)strength*=1.f-smoothstep(1075.f,1112.f,q.y);
        if(!first && abs(q.x-181.f)<8.f && abs(q.y-812.f)<20.f){offset=q.x-181.f;radius=8.f;strength=1.f;}
        if(!first && abs(q.x-101.f)<8.f && q.y<1074.f){
            offset=q.x-101.f;radius=6.f;strength=1.f;
        }
        if(q.x<105.f && abs(q.y-(first?389.f:1069.f))<4.f){
            offset=q.y-(first?389.f:1069.f);n=float2(0,1);radius=4.f;strength=1.f;
        }
        strength*=1.f-smoothstep(.46f,1.f,abs(offset)/radius);
        if(strength>.001f){
            float2 loc=x-n*offset*2.f;
            float2 u=donor(image,prev,l,x,32.f),v=donor(image,next,r,x,32.f);
            float a=Y(image,loc-2.f*n*radius), b=Y(image,loc+2.f*n*radius);
            float spatial=mix(a,b,saturate(.5f+.5f*offset/radius));
            float chosen=first?u.x:v.x,quality=first?u.y:v.y;
            float fill=mix(spatial,chosen,1.f-smoothstep(.035f,.108f,quality));
            float t=smoothstep(.006f,.052f,abs(fill-c));
            c=mix(c,fill,strength*t);
        }
    }
    // A physical join between two different moments. Never transport
    // across it to repair the people. Treat only same-side damage.
    if(frame==16860||frame==16862){
        bool first=frame==16860;
        float2 z=(x-float2(64,80))*.1125f;
        float seam=232.f-z.x*.005f;
        bool top=z.y<seam;
        float strength=0;
        if(first){
            strength=max(strip(z.y,218.f,9.f),strip(z.y,244.f,7.f));
            strength=max(strength,strip(z.y,seam,3.4f));
            strength=max(strength,strip(z.y,261.f,3.25f));
            strength=max(strength,strip(z.y,81.f,14.f));
        }else{
            strength=strip(z.y,76.f,27.f);
        }
        if(strength>.001f){
            float2 ref=first&&top?donor(image,prev,l,x,31.f):donor(image,next,r,x,31.f);
            float conf=1.f-smoothstep(.04f,.096f,ref.y);
            float y=.25f*(Y(image,x+float2(0,-5))+Y(image,x+float2(0,5))+Y(image,x+float2(-5,0))+Y(image,x+float2(5,0)));
            float shade=smoothstep(.015f,.089f,ref.x-c);
            float around=smoothstep(.015f,.058f,y-c);
            float near=first?strip(z.y,seam,3.1f):0.f;
            float alpha=max(mix(.32f,.91f,around),near)*conf;
            c=mix(c,ref.x,strength*shade*alpha);
        }
    }
    dst.write(float4(c),p);
}

// These are broad search limits, in units of a 360 by 270 inspection.
// The limits supply no pixel values. A registered residual must
// support the correction. Positive sign means light damage in this scan.
float spot(float2 v,float a,float b,float w,float h){
    return 1.f-smoothstep(.63f,1.f,length((v-float2(a,b))/float2(w,h)));
}

float locate(int frame,float2 v,thread float& polarity,thread float& force){
    polarity=0.f;force=0.f;
    switch(frame){
        case 176: polarity=1;return strip(v.y,270,2.7);
        case 297: polarity=-1;return spot(v,168,160,18,18);
        case 362: polarity=1;force=strip(v.y,51,3.2);return max(force,1.f-smoothstep(58.f,78.f,v.y));
        case 380: case 382: polarity=-1;return spot(v,328,66,23,27);
        case 686: polarity=1;return spot(v,10,61,16,31);
        case 771: polarity=1;return spot(v,176,119,15,20);
        case 875: polarity=1;return spot(v,186,257,49,42);
        case 975: polarity=-1;return spot(v,154,33,22,55);
        case 1221: return max(spot(v,64,203,15,22),strip(v.y,182.f+.227f*(v.x-158.f),2.8f)*strip(v.x,203,79));
        case 1354: force=max(strip(v.y,54,3),strip(v.y,1,7));return max(force,1.f-smoothstep(55.f,66.f,v.y));
        case 1556: polarity=1;return spot(v,216,152,18,24);
        case 1671: return spot(v,96,147,15,22);
        case 1779: case 2389: {
            polarity=-1;force=strip(v.y,233.6f,3.25f);
            float keepShadow=max(smoothstep(123.f,152.f,v.x),smoothstep(220.f,228.f,v.y));
            return max(force,keepShadow*strip(v.y,233.6f,39));
        }
        case 1815: polarity=-1;return spot(v,94,39,11,14);
        case 1977: polarity=1;return spot(v,309,160,9,9);
        case 1978: polarity=1;return spot(v,172,82,14,12);
        case 2041: polarity=1;return spot(v,343,140,10,10);
        case 2053: return spot(v,181,31,12,12);
        case 2178: polarity=-1;return max(spot(v,250,3,30,30),spot(v,90,40,21,22));
        case 2179: polarity=-1;return spot(v,210,259,18,19);
        case 2218: polarity=1;return spot(v,219,162,9,9);
        case 2341: polarity=-1;return strip(v.y,7,14);
        case 2342: polarity=-1;return strip(v.y,20,27);
        case 2999: polarity=1;return spot(v,358,13,19,25);
        case 3149: return max(spot(v,198,247,86,36),spot(v,258,225,10,10));
        case 3306: polarity=-1;return strip(v.y,197,29)*(1.f-spot(v,249,222,38,24));
        case 3307: polarity=-1;return strip(v.y,13,16);
    }
    return 0;
}

// Local print damage. Bridge the two clean neighbours for a reference
// measured independently of the density of the damaged exposure.
kernel void blemish(Field image T(0),Target out T(1),Field prev T(2),Field next T(3),
                     Field f T(4),Field g T(5),device const Metric*m B(0),constant int*args B(1),P){
    int k=args[0],src=args[1];
    float2 x=float2(p)+.5f, q=(x-float2(64,80))*.5f;
    float c=Y(image,x);
    bool splice=src==16214;
    bool stain=src==12609||src==12611;
    float region=1;
    bool localised=!splice&&!stain&&src!=12560&&src!=12561;
    float polarity=0,force=0;
    // Map each hand-checked window using the same survey as the master.
    float4 corr=m[k].corr;
    float2 zone=(x-centre-corr.xy-turn(x-centre)*corr.z/1200.f)*.1125f+float2(180,135);
    int shot=((src-11520)/3)*2+((src-11520)%3==2?1:0);
    if(localised)region=locate(shot,zone,polarity,force);
    if(stain){
        region=src==12609?(1.f-smoothstep(331.f,382.f,q.x))*smoothstep(230.f,290.f,q.y):
                (1.f-smoothstep(164.f,220.f,q.x))*(1.f-smoothstep(222.f,264.f,q.y));
    }
    if(src==12560)region=smoothstep(944.f,1074.f,q.y)*smoothstep(630.f,825.f,q.x)*(1.f-smoothstep(1075.f,1244.f,q.x));
    if(splice){
        region=smoothstep(884.f,921.f,q.y);
        // Vertical slot in the street lines up 40 scan pixels to the left
        // below the cement line. Keep the action present on both sides.
        if(q.y>=1051.f)x.x-=40.f;
        c=Y(image,x);
    }
    if(region<=0.f){out.write(float4(c),p);return;}
    float4 d=.5f*(m[k-1].move-m[k].move);
    float2 z=(x-centre)/1200.f;
    float2 mid=x-d.xy-d.w*turn(z);
    if(splice)mid=float2(p)+.5f-float2(36.f,18.f);
    float2 v=f.sample(smp,mid/8.f).xy;
    for(int i=0;i<2;i++){
        v=.5f*(f.sample(smp,(mid-v)/8.f).xy-g.sample(smp,(mid+v)/8.f).xy);
    }
    float2 a=mid-v,b=mid+v;
    float A=Y(prev,a),Bv=Y(next,b);
    float target=.5f*(A+Bv);
    if(localised){
        float3 h=0;
        for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
            float2 off=float2(i,j)*1.7f;
            h+=.04f*float3(Y(image,x+off),Y(prev,a+off),Y(next,b+off));
        }
        float delta=c-target;
        float low=h.x-.5f*(h.y+h.z);
        float gate=polarity==0.f?1.f:polarity;
        float err=polarity==0.f?abs(delta):gate*delta;
        float dev=polarity==0.f?abs(low):gate*low;
        float consistent=1.f-smoothstep(.035f,.105f,abs(h.y-h.z));
        float reliability=consistent*(1.f-.55f*smoothstep(.055f,.17f,abs(A-Bv)));
        float shared=smoothstep(.022f,.096f,err)*smoothstep(.009f,.057f,dev);
        float obvious=smoothstep(.098f,.205f,err)*smoothstep(.05f,.122f,dev);
        float weight=max(shared*reliability,obvious);
        weight=max(weight,force*max(smoothstep(.005f,.04f,err),.62f*reliability));
        // For a broad deposit suppress the transition fringe too.
        if(shot==875||shot==975||shot==1671||shot==297||shot==2053||shot==1815)
            weight=max(weight,reliability*smoothstep(.009f,.038f,dev));
        if(shot==1779||shot==2389||shot==3306||shot==3307||shot==2341||shot==2342){
            float hint=1.f-smoothstep(.042f,.14f,abs(h.y-h.z));
            float damage=smoothstep(.009f,.058f,max(target-c,.78f*abs(low)));
            weight=max(weight,.92f*damage*hint);
        }
        c=mix(c,target,weight*region);
    }else if(stain){
        float3 mean=0;
        for(int i=-2;i<=2;i++)for(int j=-2;j<=2;j++){
            float2 s=2.3f*float2(i,j);
            mean+=float3(Y(image,x+s),Y(prev,a+s),Y(next,b+s))*.04f;
        }
        float diff=0.5f*(mean.y+mean.z)-mean.x;
        float mask=smoothstep(.022f,.094f,diff)*smoothstep(.003f,.069f,target-c);
        float shared=1.f-smoothstep(.02f,.088f,abs(mean.y-mean.z));
        mask=max(mask,shared*smoothstep(.039f,.165f,diff));
        float blend=1.f-smoothstep(.026f,.133f,abs(A-Bv));
        float restore=c+diff*.94f;
        // Retain some of the texture under the translucent stain.
        float fixed=mix(restore,target,.58f+.32f*blend);
        c=mix(c,fixed,region*mask);
    }else if(splice){
        float t=q.y;
        float shadow=smoothstep(1029.f,1044.f,t)*(1.f-smoothstep(1057.f,1070.f,t));
        float fragile=(1.f-smoothstep(38.f,68.f,abs(t-976.f)))+
                      (1.f-smoothstep(32.f,57.f,abs(t-1103.f)));
        float line=1.f-smoothstep(3.f,10.f,abs(t-1165.f));
        fragile=max(fragile,smoothstep(1152.f,1180.f,t));
        // Measure the density along this row relative to the surroundings.
        float sum=0,wt=0;
        for(int i=-48;i<=48;i++){
            float2 r=x+float2(i*21,0);
            float2 s=r+float2(t>1051.f?40.f:0.f,0);
            float u=Y(image,r);
            float ref=.5f*(Y(image,float2(s.x,80+2*1019))+Y(image,float2(s.x-40,80+2*1070)));
            float w=smoothstep(.14f,.38f,ref)/(1.f+sq((ref-u)/.3f));
            sum+=w*(ref-u);wt+=w;
        }
        float adjust=clamp(sum/max(wt,1.f),-.06f,.23f);
        float density=clamp(max(shadow,line)+.33f*fragile,0.f,1.f);
        float corrected=c+adjust*density*mix(.33f,1.f,smoothstep(.112f,.272f,c));
        float3 h=0;
        for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++) {
            float2 off=float2(i,j)*2.34f;
            h+=float3(Y(image,x+off),Y(prev,a+off),Y(next,b+off))*.04f;
        }

        float ring=max(fragile,line);

        corrected=mix(corrected,mix(h.x,corrected,.25f),ring*.52f);
        float agreement=1.f-smoothstep(.035f,.107f,abs(h.y-h.z));
        agreement*=1.f-.55f*smoothstep(.053f,.136f,abs(A-Bv));
        float body=smoothstep(432.f,493.f,q.x)*(1.f-smoothstep(636.f,710.f,q.x));
        float consistent=1.f-smoothstep(.04f,.124f,abs(h.x-.5f*(h.y+h.z)));
        float guard=1.f-body*(1.f-.75f*consistent);
        float w=agreement*guard*max(density,.93f*fragile);
        c=mix(corrected,target,w);
        // At the overlap there are two impressions. Use a short
        // cross-section, especially where movement rules out a donor.
        float joint=smoothstep(1039.f,1044.f,t)*(1.f-smoothstep(1057.f,1064.f,t));
        if(joint>0.f){
            float rx=float(p.x)+.5f;
            float lo=0,hi=0;
            for(int j=-3;j<=3;j++){
                lo+=Y(image,float2(rx,80.f+2.f*1039.f+j))/7.f;
                hi+=Y(image,float2(rx-40.f,80.f+2.f*1065.f+j))/7.f;
            }
            float ref=mix(lo,hi,smoothstep(1041.f,1062.f,t));
            float shared=1.f-smoothstep(.037f,.19f,abs(hi-lo));
            float factor=max(.69f*body,.43f*shared);
            c=mix(c,ref,joint*factor);
        }
    }else{
        // Broad flare. Measure only the low-frequency density departure.
        float sum=0,wt=0;
        for(int i=-5;i<=5;i++)for(int j=-5;j<=5;j++){
            float2 u=float2(i,j)*15.f;
            float pre=Y(prev,a+u),post=Y(next,b+u),now=Y(image,x+u);
            float w=exp(-.046f*float(i*i+j*j))/(1.f+sq((pre-post)/.102f));
            float delta=now-.5f*(pre+post);
            sum+=w*clamp(delta,-.1f,.24f);wt+=w;
        }
        c-=region*clamp(sum/wt,-.016f,.195f)*.91f;
    }
    out.write(float4(c),p);
}

#elif MARKET_STAGE == 2
#include <metal_stdlib>
using namespace metal;
typedef texture2d<float,access::sample> Field;
typedef texture2d<float,access::write> Target;
typedef texture2d<uint,access::read> Raw;
constexpr sampler smp(coord::pixel, address::clamp_to_edge, filter::linear);
constexpr sampler pt(coord::pixel, address::clamp_to_edge, filter::nearest);
#define P uint2 p [[thread_position_in_grid]]
#define T(n) [[texture(n)]]
#define B(n) [[buffer(n)]]
float Y(Field a,float2 x){return a.sample(smp,x).x;}
float sq(float v){return v*v;}
float norm2(float2 v){return dot(v,v);}
float2 turn(float2 v){return float2(-v.y,v.x);}
kernel void reduce2(Field a T(0),Target b T(1),P) {
    float2 q=float2(p)*2.f+1.f;
    // Feed a low-aliased image to the next level.
    b.write((a.sample(smp,q-.75f)+a.sample(smp,q+.75f)+a.sample(smp,q+float2(-.75,.75))+a.sample(smp,q+float2(.75,-.75)))*.25f,p);
}

// Overlapping blocks. Motion in pixels of this level, centres 4 apart.
// Fit local offset as well as translation. The prior breaks ties in flat areas.
float patch(Field a,Field b,float2 x,float2 v,float limit){
    float sum=0, s2=0;
    for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
        float2 z=x+float2(i,j)*1.75f;
        float r=clamp(Y(b,z+v)-Y(a,z),-limit,limit);
        sum+=r; s2+=r*r;
    }
    return max(0.f,s2*.04f-.78f*sq(sum*.04f));
}
kernel void matchBlocks(Field a T(0),Field b T(1),Field prior T(2),Target dst T(3),constant int &level B(0),P){
    float2 x=(float2(p)+.5f)*4.f;
    bool coarse=level==6;
    float2 pred=coarse?float2(0):prior.sample(smp,x/8.f).xy*2.f;
    float2 v=pred;
    float best=patch(a,b,x,v,.13f);
    if(!coarse){
        // Also test the four distinct parents; interpolating two motions across an edge can be very wrong.
        float2 tl=floor(x/8.f-.5f)+.5f;
        for(int k=0;k<4;k++){
            float2 q=prior.sample(pt,tl+float2(k%2,k/2)).xy*2.f;
            float e=patch(a,b,x,q,.13f)+.000033f;
            if(e<best){best=e;v=q;}
        }
    }
    int R=coarse?5:(level>=3?2:1);
    float2 seed=v;
    for(int j=-R;j<=R;j++)for(int i=-R;i<=R;i++){
        float2 off=float2(i,j);
        float2 q=seed+off;
        float e=patch(a,b,x,q,.13f)+(coarse?.000006f:.000038f)*norm2(off);
        if(e<best){best=e;v=q;}
    }
    // Robust subpixel translation. Symmetric derivatives and ridge prior along weak eigenvectors.
    float qual=0.f;
    for(int it=0;it<2;it++){
        float3 H=0.f;float2 g=0.f,gd=0.f;float rsum=0.f,wt=0.f;
        for(int j=-3;j<=3;j++)for(int i=-3;i<=3;i++){
            float2 z=x+float2(i,j)*1.25f;
            float r=Y(b,z+v)-Y(a,z);
            float2 u=float2(.875f,0);
            float2 da=float2(Y(a,z+u)-Y(a,z-u),Y(a,z+u.yx)-Y(a,z-u.yx));
            float2 db=float2(Y(b,z+v+u)-Y(b,z+v-u),Y(b,z+v+u.yx)-Y(b,z+v-u.yx));
            float2 D=(da+db)/3.5f;
            float w=1.f/(1.f+110.f*r*r+.055f*float(i*i+j*j));
            H+=w*D.xxy*D.xyy;g+=w*D*r;
            rsum+=w*r;gd+=D*w;wt+=w;
        }
        H-=.9f*gd.xxy*gd.xyy/wt; g-=.9f*gd*rsum/wt;
        qual=(H.x*H.z-H.y*H.y)/max(H.x+H.z,1.e-6f);
        float ridge=level==1?.008f:.0017f;
        H.xz+=ridge;
        float det=max(H.x*H.z-H.y*H.y,1.e-9f);
        v-=clamp((H.zx*g-H.y*g.yx)/det,-.72f,.72f);
    }
    dst.write(float4(v,sqrt(best),max(0.f,qual)),p);
}
// The timeline describes support for materials, never replacement picture content.
// All distances are in 1/8 master pixels. Swatches give R'-Y' and B'-Y'.
struct Index {int type,swatch,start,n,ramp;};
struct Pose {int k;float x,y,w,h;};
struct Region {float4 rect;float2 dye;float alpha;int type;};
constant float2 pad(48,36);
float readY(Raw r,int2 q){return (float(r.read(uint2(clamp(q,0,int2(2879,2159)))).x)-64.f)/876.f;}
kernel void inputLuma(Raw r T(0),Target a T(1),P){
 int2 q=2*int2(p)-int2(96,72);
 a.write(float4((readY(r,q)+readY(r,q+int2(1,0))+readY(r,q+int2(0,1))+readY(r,q+1))*.25f),p);
}
float4 rect(Pose a){return float4(a.x,a.y,a.w,a.h);}
kernel void interpolate(device Index* track B(0),device Pose* points B(1),device float2* dyes B(2),device Region* list B(3),constant int2& job B(4),P){
 int k=job.y,n=0;
 for(int i=0;i<job.x;i++){
   Index ix=track[i];int start=ix.start,end=start+ix.n-1;
   int a=points[start].k,b=points[end].k;
   if(k<a||k>b)continue;
   int l=start;
   while(l<end&&points[l+1].k<k)l++;
   int r=min(l+1,end);
   float t=float(k-points[l].k)/max(1,points[r].k-points[l].k);
   float4 pos=mix(rect(points[l]),rect(points[r]),t);
   float weight=ix.ramp>0?smoothstep(0.f,float(ix.ramp),float(1+min(k-a,b-k))):1.f;
   list[++n]=Region{pos,dyes[ix.swatch],weight,ix.type};
 }
 list[0].type=n;
}
float S(float a,float b,float v){float t=saturate((v-a)/(b-a));return t*t*(3-2*t);}
float box(float d,float r,float soft){return S(r+soft,r-soft,abs(d));}
float oval(float2 d,float soft=.17f){return box(length(d),1,soft);}
float2 flesh(float2 dye,float y,float2 u){
 float flush=exp(-5*sq(u.y-.14f)-10*sq(abs(u.x)-.46f));
 float2 c=dye+float2(.023,.017)*flush;
 return mix(c*float2(.88,.67),c,S(.06,.41,y)) + float2(.025,.022)*S(.2,.7,u.y);
}
constant float2 ink(-.011,.019), cloud(-.043,.082), steel(-.051,.054),paper(.025,-.041),cream(.068,-.135);
constant float2 windows(-.098,.049),copper(-.086,-.011),wood(.118,-.104),gold(.16,-.225),wool(.062,-.055);
constant float2 brass(.174,-.207), hide(.082,-.051), blueSuit(-.065,.098),scarlet(.26,-.061);

// Look for a continuous expanse of high-key sky. A short pinhole, fine wire or
// scratch above a pixel should not interrupt the matte all the way to the ground.
kernel void skyline(Field y T(0),Field broad T(1),Target out T(2),P){
 float occlusion=0;
 for(int j=0;j<510;j++){
   float2 q=float2(p.x+.5f,j+.5f)+pad;
   float v=Y(y,q),b=Y(broad,q*.5);
   float solid=S(.66,.53,mix(v,b,.2));
   occlusion+=solid;
   float sky=S(.59,.72,v)*S(12,3,occlusion);
   out.write(float4(sky),uint2(p.x,j));
 }
}
kernel void materials(Field luma T(0),Field middle T(1),Field avg T(2),Target result T(3),Field air T(4),Field motion T(5),device const Region*list B(0),constant int& k B(1),P){
 float2 p1=float2(p)+.5f, q=p1*.25f;float x=q.x,y=q.y;
 float l=Y(luma,p1+pad),m=Y(middle,(p1+pad)*.5f),v=Y(avg,(p1+pad)*.125f);
 float a=mix(m,v,.34f);
 float4 tower=list[1].rect,edges=list[2].rect;
 float cx=tower.x, top=tower.y, wide=tower.z, base=tower.w;
 float dx=x-cx,dy=y-base;
 float2 uv=0;
 float sky=0, lift=0;
 
 if(k<=3179){
   // Two receding streets, then the projecting central block of the terminal.
   float right=edges.y;
   float scale=wide/11;
   float warmSide=S(cx-10,cx+10,x);
   float2 wall=mix(float2(.055,-.037),float2(.047,-.067),warmSide);
   float bright=S(.22,.52,a);
   uv=mix(mix(cloud*.55,wall,.28+.43*warmSide),wall,bright);
   uv=mix(uv,windows,S(.35,.11,m)*S(.10,.29,v+.095));
   uv=mix(uv,paper,S(.66,.9,l)*.65);
   float wh=base-top;
   float terminal=box(dx,wide*5.1,wide*.35)*S(top-1,top+1,y)*S(base+3,base-2,y);
   float towerMask=box(dx,wide*.5,1.45)*S(top+.1*wh,top-.14*wh,y)*S(top-5.45*wide,top-4.6*wide,y);
   float face=box(length(float2(dx,(y-(top-1.68*wide)))),wide*.26,.04*wide);
   float2 stone=mix(float2(-.019,.033),float2(.027,-.035),S(.15,.62,a));
   float arches=S(.12,.23,(y-top)/wh)*S(.9,.79,(y-top)/wh);
   float2 ferry=mix(stone,mix(float2(-.055,.028),windows,.6),arches*S(.48,.30,a)*S(.06,.17,a));
   uv=mix(uv,ferry,terminal);
   uv=mix(uv,mix(stone,mix(copper,paper,face),S(1.9,2.8,(top-y)/wide)),towerMask);
   // Blue-sensitive film compresses cloudless sky and high horizon haze together.
   float core=Y(air,p1);
   float side=max(Y(air,p1+float2(7,0)),Y(air,p1-float2(7,0)));
   side=max(side,.85f*max(Y(air,p1+float2(16,0)),Y(air,p1-float2(16,0))));
   sky=max(core,side*S(.677,.816,l))*S(top+6,top+1,y);
   sky*=1-towerMask*S(.88,.756,l)*S(4.3f,2.8f,(top-y)/wide);
   sky*=mix(1.f,S(.802,.912,l),S(right+2,right+23,x)*S(868,1033,k));
   sky*=mix(1.f,S(.832,.909,l),S(edges.x-2,edges.x-19,x)*S(1280,850,k));
   sky*=mix(1.f,S(.769,.873,l),S(2490,2675,k));
   sky*=S(2773,2725,k);
   float t=saturate((base-y)/max(base,95.f));
   float2 blue=mix(float2(-.075,.083),float2(-.174,.169),t);
   uv=mix(uv,blue,sky);lift-=sky*(.071+.117*t);
   // Rails and paving converge on the cable slot. Centre lane and setts differ.
   float slot=mix(cx,edges.z,y/270);
   float rad=abs(x-slot), z=max(1.f,y-edges.w);
   float centre=box(rad,.283*z,2);
   float metal=max(box(rad,.285*z,.9),box(rad,.006*z,.55));
   metal*=S(.018,.002,min(abs(rad/z-.284),abs(rad/z-.006)));
   float shoulder=S(.97,1.53,rad/z);
   float2 road=mix(float2(.018,-.028),float2(.044,-.057),centre);
   road=mix(road,float2(.048,-.061),shoulder);
   float gloss=S(.49,.69,m)*S(.10,.24,m-v+.114)*S(.56,.18,centre);
   road=mix(road,cloud,gloss);
   road=mix(road,steel,metal*.56*S(.018,.067,abs(l-v)));
   float lit=S(.16,.435,a);
   road=mix(float2(-.027,.047),road,lit);
   float paving=S(-3,4,dy);
   float band=S(-22*min(1.6f,scale),-6,dy)*S(28,4,dy);
   uv=mix(uv,mix(ink,wood,S(.16,.45,m)),band*.4);
   uv=mix(uv,road,paving);
   uv=mix(uv,mix(float2(-.021,.032),float2(.027,-.032),lit),paving*S(2840,3000,k));
   float clothes=S(.23,.08,a)*S(-14,-4,dy);
   uv=mix(uv,ink,clothes);
   uv=mix(uv,mix(ink,float2(.026,-.034),S(.17,.64,a)),S(3110,3179,k));
   uv*=mix(1.f,.68f,S(.33,.065,wide/100.f)*box(dx,43,49)*box(dy,30,28));
 }else if(k<=3480){
   // Stone, cast metal, deep shadow. Glazing and moving subjects get separate tracks.
   uv=mix(ink,float2(.026,-.034),S(.17,.64,a));
   uv=mix(uv,float2(-.023,.041),S(.20,.065,v));
 }else{
   // Reverse view against the light. Do not treat the shining pavement as sky.
   float2 co=mix(ink,float2(.055,-.046),S(.11,.44,v));
   float x0=edges.z;float vanish=edges.w;
   float far=box(x-x0,36,43)*box(y-103,50,29);
   co=mix(co,cloud,.61*far);
   sky=Y(air,p1)*S(96,38,y)*S(.738,.897,v);
   co=mix(co,float2(-.147,.097),sky);
   lift-=.073*sky;
   float2 road=mix(float2(.023,-.040),float2(.046,-.055),box((x-x0)/max(3.f,y-vanish),.32,.06));
   uv=mix(co,mix(cloud,road,S(.25,.63,a)),S(108,145,y));
   uv=mix(uv,ink,S(.31,.13,a)*S(87,112,y));
 }
 for(int i=3;i<=list[0].type;i++){
  Region r=list[i];
  float2 extent=r.rect.zw;
  float2 diff=q-r.rect.xy;
  float2 u=diff/extent;
  float2 ab=abs(u);
  if(max(ab.x,ab.y)>1.48f)continue;
  float2 c=r.dye;
  float w=1,patch=0;
  float aa=min(.29f,.77f/min(extent.x,extent.y)+.065f);
  float rect=box(u.x,1,aa)*box(u.y,1,aa);
  switch(r.type){
   case 2: // facade
   case 5: // brick
    w=rect*(r.type==2?.82:.77);
    c=mix(mix(cloud*.61,c,.5),c,S(.155,.49,a));
    c=mix(c,windows,S(.31,.08,m)*S(.13,.31,v+.08));
    c=mix(c,paper,S(.54,.83,l)*(r.type==5?.9:.6));
    w*=1-sky;break;
   case 3: // window
    w=rect*S(.15,.28,a)*S(.636,.41,a);
    c=mix(c,steel,S(.38,.56,m));break;
   case 4: // lettering
    w=rect*(1-sky)*S(.135,.262,a)*S(.70,.55,a);
    c=mix(c,paper,S(.43,.65,l));c*=k>3480?.48:.68;break;
   case 6: // approaching cable cars
   case 21: // side
   {
    float roof=S(-.6,-.73,u.y),pane=S(-.68,-.58,u.y)*S(.15,.027,u.y);
    w=rect*S(.65,.39,m)*(1.-.5*roof*S(.28,.53,m));
    float2 enamel=c;
    if((c.x>0&&c.x<.155)||c.x<-.15)w=rect;
    if(r.type==6)w*=(1-S(.72,.98,u.y))*(1-.62*S(.865,1.01,ab.x));
    if(r.type==21)w*=S(.427,.24,m);
    if(r.type==6)w*=1-.96*S(.62,.97,ab.x)*S(-.59,-1.,u.y);
    float2 trim=mix(c,cream,.36);
    if(abs(c.x-.075)<.001)trim=scarlet*mix(.28,1.,S(11,22,extent.x));
    c=mix(c,trim,pane);
    c=mix(c,float2(-.047,.029),pane*S(.416,.156,m));
    c=mix(c,mix(float2(.06,-.09),ink,S(.45,.13,m)),roof);
    if(r.type==6)c=mix(c,ink,S(.72,.95,u.y));
    if(r.type==6 && (enamel.x<-.15||abs(enamel.x-.075)<.001)){
       // A high-key front separated from the dark upper glazing. Do not drag
       // light blue out onto darker cobbles when the car expands in perspective.
       float enamelWeight=S(.41,.65,m);
       float mask=mix(S(.98,.78,ab.x),1.f,enamelWeight);
       w*=mask*mix(1.f,.16+.84*enamelWeight,S(.515,.84,u.y));
       w*=1.-.8*(1-enamelWeight)*S(.48,.90,ab.x)*S(.0,.27,u.y);
    }
    c=mix(c,gold*.76,S(.2,.3,l)*S(.5,.34,v)*S(.14,.28,l-v)*S(.12,.2,u.y));
    float placard=S(.31,.213,abs(u.x+.651))*S(.29,.222,abs(u.y-.391))*S(.16,.35,enamel.x);
    c=mix(c,mix(wood*.44,cream,S(.287,.39,l)),placard);
    c=mix(c,paper,S(.64,.79,l));
    c*=.84;
    patch=.027;break;
   }
   case 7: // automobile
   case 8: // passenger carriage
   {
    w=box(u.y,1,aa+.035)*box(u.x,.96-.06*ab.y,.125)*S(.374,.176,m);
    float canvas=S(-.07,-.31,u.y);
    c=mix(c,r.type==7?hide:float2(.094,-.092),canvas);
    float rims=S(.38,.76,u.y)*S(.64,.83,ab.x);
    c=mix(c,r.type==7?float2(.152,-.064):wood,rims);
    c=mix(c,brass,S(.24,.50,l)*S(.14,.28,l-v)*S(-.2,.15,u.y));
    c=mix(c,ink,S(.42,.92,u.y));
    c*=.76;patch=.009;break;
   }
   case 9: // wagon
   case 17: // horse
    w=oval(float2(u.x,u.y/(r.type==9?1.19:1.)),.21)*S(.395,.18,m);
    c=mix(c,ink,.62*S(.155,.03,m));patch=.021;break;
   case 10: // faces
   case 15: { // hands
    w=oval(u,.24+aa*.34);
    // Avoid borrowing the cheek tone for a plain wall or the surrounding pavement.
    float2 o=float2(min(17.f,extent.x*2.6f),0);
    float4 neighbours=float4(Y(luma,p1+pad-o),Y(luma,p1+pad+o),Y(luma,p1+pad+o.yx),Y(luma,p1+pad-o.yx));
    float variance=dot(neighbours-l,neighbours-l);
    float activity=S(.003,.046,variance);
    w*=S(.049,.152,m)*S(.875,.67,m);
    w*=mix(.17f+.83f*activity,1.f,S(.50,.236,v));
    w*=1-.73*S(.43,.62,v)*S(.56,.94,length(u));
    if(r.type==15)w*=S(.20,.39,l)*.73;
    // Avoid coloring the stationary column when the nose overlaps it.
    if(r.type==10 && k>=2934 && k<=2968)w*=S(-.92,-.38,u.y)*.81;
    if(r.type==10 && k>=3184 && k<3212 && r.rect.x>140 && r.rect.x<188)
       w*=S(-.95,-.52,u.x-.22*u.y);
    if(r.type==10 && k>=3184 && k<3212 && r.rect.x>190 && r.rect.x<220)
       w*=S(-.9,-.14,u.y);
    if(k>3560&&r.type==15&&q.y>215)w=max(w,oval(u,.23)*S(.085,.22,m)*.82*S(.58,.30,v));
    c=flesh(c,l,u)*.78;patch=.026;
    break;
   } case 11: // tailored wool
   case 13: // hat
    w=oval(float2(u.x,u.y*(r.type==11?.78:1.)),.18)*box(u.y,1,.12)*S(.403,.26,m);
    c=mix(c,paper,S(.36,.60,l));patch=.012;break;
   case 12: // textiles in sun
    w=oval(u,.19)*S(.10,.226,m)*S(.813,.60,m);break;
   case 14: // paper and linen
    w=rect*S(.21,.56,m);break;
   case 16: // small full figures
   case 22: // newspaper carrier
   {
    float torso=box(u.x,.9,.21)*box(u.y-.008,.61,.138);
    float head=oval((u-float2(0,-.798))/float2(.48,.218),.21);
    w=max(torso,max(head,box(u.x,.635,.23)*box(u.y-.61,.418,.12)))*S(.389,.177,m);
    float face=S(31,12,extent.y)*head*box(u.y+.74,.10,.04)*S(.06,.25,m);
    float print=S(.26,.49,l)*S(-.77,-.46,u.y);
    c=mix(c,paper,print);c=mix(c,float2(.14,-.12),face);patch=.016+.04*face;break;
   }
   case 18: // vehicle wheels
    w=box(length(u)-.42,.378,.10)*S(.34,.172,m);c=mix(c,steel,S(.18,.315,l))*.59;break;
   case 19: // plaster or solid surface
    w=rect*S(.27,.46,v)*.49;break;
   case 20: // glass and metal in heavy shadow
    w=rect*S(.308,.11,a)*box(u.y+.06-.09*u.x,.81,.11);
    c=mix(c,ink,box(u.y+.21,.388,.06)*.77); c*=.59;break;
   case 23: // roof
    w=rect*S(.7,.42,m)*S(.10,.21,m);
    if(k<100 && extent.x>55.)w*=box(u.y+.46*u.x,.779,.16)*.8;
    break;
   case 24: // light trim
    w=rect*S(.24,.47,m)*(1-sky);break;
   case 26: // folding hood and loose flap
    w=rect*mix(1.f,S(.448,.20,v),S(.77,1.,max(ab.x,ab.y)));
    c=mix(c,ink,S(.36,.72,m)*.75);
    c=mix(c,ink,S(.187,.05,v)*.57);
    break;
   case 25: // freight
    w=rect*S(.50,.27,a);c=mix(c,ink,S(.157,.055,m));break;
   default:
    w=rect*S(.27,.46,v)*.49;break;
  }
  // Estimate membership along soft boundaries from measured motion at
  // three interior samples. Loosen on blur and on articulated movement.
  if(w>.01 && k>0 && k!=3481 && k!=3561 && r.type>=6 && r.type!=19 && r.type!=20 && r.type!=24){
    float2 centre=r.rect.xy+pad*.25f;
    float2 off=extent*.28f;
    float4 here=motion.sample(smp,q+pad*.25f);
    float2 v0=motion.sample(smp,centre).xy;
    float2 v1=motion.sample(smp,centre+off).xy;
    float2 v2=motion.sample(smp,centre-off).xy;
    float error=min3(distance(here.xy,v0),distance(here.xy,v1),distance(here.xy,v2));
    float edge=S(.41,.96,max(ab.x,ab.y));
    float stable=S(.068,.02,here.z);
    w*=1.f-.91*stable*edge*S(1.8,6.5,error);
    if(r.type==7||r.type==17||r.type==11||r.type==16||r.type==9||r.type==25){
       w*=mix(1.,S(.364,.19,m),edge);
    }
  }
  if(k>=3481&&r.type==6){
     w*=S(.52,.31,a);
     if(k>3560)w*=S(123,113,y);
     c*=k>3560?.47:.64;
  }
  if(k>=3561 && r.type==11 && r.rect.x>=193 && r.rect.x<217 && y<139)w*=.35;
  if(k>3050&&(r.type==16||r.type==11))c*=.81f;
  if(k>=3561&&k<=3591&&r.type==10&&r.rect.x>310&&r.rect.y<171)
      w*=S(10,17,abs(x-(243+3.31f*(k-3561))));
  // The lower strip at the last splice is a later instant. Use it as
  // recorded, with restrained shade and paper tones only.
  if(k==3560)w*=S(237,235,y);
  w*=r.alpha;
  uv=mix(uv,c,w);lift=mix(lift,patch,w);
 }
 float2 bounce=mix(float2(-.007,.012),float2(.008,-.011),S(.16,.68,v));
 uv+=bounce;
 if(k==3560&&y>235.6)uv=mix(uv,mix(ink,paper,S(.23,.59,a)),S(235.6,236.1,y));
 // In the reverse angle skyline brightness is unusually high.
 if(k>=3561&&k<3592&&y<80)uv*=.84;
 // Confidence subsequently follows luma structure; fourth channel is a tiny exposure offset.
 result.write(float4(uv,l,lift),p);
}
kernel void refine(Field in T(0),Target out T(1),P){
 float2 q=float2(p)+.5f;float4 x=in.sample(pt,q);
 float4 sum=x;float wt=1;
 for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
   float2 d=float2(i,j);
   float4 t=in.sample(smp,q+d*3.13);
   float g=1.f/((1+196*sq(t.z-x.z))*(1+.26*dot(d,d)));
   sum+=g*t;wt+=g;
 }
 float4 h=sum/wt;h.z=x.z;out.write(h,p);
}
// Robust frame-wide light pulse. Use a time second difference after alignment,
// so a steady change of illumination gives no correction.
kernel void pulse(Field prev T(0),Field cur T(1),Field next T(2),Field fm T(3),Field fp T(4),
                  device float* result B(0),constant int& k B(1),uint i [[thread_position_in_grid]]){
 float estimate=0;
 for(int it=0;it<3;it++){
    float2 accum=0;
    for(int j=i;j<96*72;j+=32){
       float2 q=float2(j%96,j/96)*float2(3.6f)+float2(20,16);
       float4 a=fm.sample(smp,q),b=fp.sample(smp,q);
       float v=Y(cur,q*.5);
       float m=Y(prev,(q+a.xy*.25)*.5),p=Y(next,(q+b.xy*.25)*.5);
       float e=.5*(m+p)-v;
       float w=S(.06,.022,max(a.z,b.z))*S(.145,.04,abs(m-p));
       w/=1+sq((e-estimate)*(it?48:20));
       accum+=float2(w*e,w);
    }
    accum=simd_sum(accum);
    estimate=accum.x/max(1.f,accum.y);
 }
 bool pass=k>0&&k<3591&&abs(k-3560)>1&&k!=3480&&k!=3481;
 if(i==0)result[0]=pass?clamp(estimate*.54f,-.017f,.017f):0.f;
}
// Additional emulsion blemish detector. Seek agreement of the photographs
// around the current exposure, checking the local range on both warped sides.
// Pixels under moving occluders and edges stay in the current image.
float blemish(float y, float2 t,Field a,Field b,Field f,Field g,float here, float small,
               int k,thread float& mixWeight) {
 mixWeight=0;
 if(k==0||k==3591||abs(k-3560)<=1||k==3480||k==3481)return y;
 float4 fm=f.sample(smp,t/4),fp=g.sample(smp,t/4);
 float2 u=t+fm.xy,v=t+fp.xy;
 float A=Y(a,u),B=Y(b,v);
 float delta=.5*(A+B)-y;
 if(abs(delta)<.073)return y;
 float select=S(.082,.025,abs(A-B))*S(.076,.151,abs(delta));
 float motion=S(4.2,.72,length(fm.xy+fp.xy))*S(9.,2.,max(length(fm.xy),length(fp.xy)));
 if(select*motion<.025)return y;
 float2 dx=float2(1.75,0);
 float4 before=float4(Y(a,u-dx),Y(a,u+dx),Y(a,u-dx.yx),Y(a,u+dx.yx));
 float4 after=float4(Y(b,v-dx),Y(b,v+dx),Y(b,v-dx.yx),Y(b,v+dx.yx));
 float4 ambient=(before+after)*.5;
 float4 d=abs(ambient-.5*(A+B));
 float structure=max(max(d.x,d.y),max(d.z,d.w));
 float dist=abs(here-.5*(A+B));
 float edge=S(.118,.025,structure)*S(.1,.02,length(before-after)*.5);
 float polarity=S(.014,.076,(small-y)*sign(delta));
 float feature=max(polarity,S(.08,.205,dist));
 mixWeight=select*motion*edge*feature;
 return y+delta*mixWeight*.945;
}
float4 follow(float2 q,Field fwd,Field back,Field other,Field low, float4 cur,thread float& confidence,thread float& mean){
 float2 u=(q+pad)*.25f;
 float4 motion=fwd.sample(smp,u);
 float2 h=q+motion.xy;
 float4 reverse=back.sample(smp,(h+pad)*.25f);
 float4 target=other.sample(smp,h);
 mean=Y(low,(h+pad)/8);
 float e=norm2(motion.xy+reverse.xy);
 float photo=sq(cur.z-target.z);
 confidence=1.f/((1.f+.29f*e)*(1.f+219.f*photo)*(1.f+483.f*sq(motion.z)));
 if(any(h<0)||h.x>1440||h.y>1080)confidence=0;
 return target;
}
kernel void transport(Field prev T(0),Field cur T(1),Field next T(2),Field fm T(3),Field bm T(4),Field fp T(5),Field bp T(6),Field lowm T(7),Field low T(8),Field lowp T(9),Target dst T(10),constant int&k B(0),P){
 float2 q=float2(p)+.5;
 float4 c=cur.sample(pt,q);float vm,vp,wm,wp;
 float4 a=follow(q,fm,bm,prev,lowm,c,wm,vm);
 float4 b=follow(q,fp,bp,next,lowp,c,wp,vp);
 if(k==0||k==3560||k==3561||k==3481)wm=0;
 if(k==3591||k==3559||k==3560||k==3480)wp=0;
 float v=Y(low,(q+pad)/8);
 float flicker=clamp((vm+vp)*.5f-v,-.029f,.029f)*.235f*min(wm,wp)*S(.109,.02,abs(vm-vp));
 float agree=S(.122,.037,length(a.xy-b.xy));
 float aw=wm*(.45+.45*agree)/(1+31*norm2(a.xy-c.xy));
 float bw=wp*(.45+.45*agree)/(1+31*norm2(b.xy-c.xy));
 float4 h=(c+aw*a+bw*b)/(1+aw+bw);
 // On the one-frame hook, the blemish can itself occlude the sky matte.
 if(k==992 && q.x>545 && q.x<659 && q.y<225){
    float4 left=prev.sample(pt,q),right=next.sample(pt,q);
    float thin=S(.765,.818,min(left.z,right.z))*S(.056,.02,abs(left.z-right.z));
    h=mix(h,.5*(left+right),thin*S(-.055,-.094,max(left.x,right.x)));
 }
 dst.write(float4(h.xy,h.w+flicker,min(wm,wp)),p);
}
float3 photographic(float y,float2 uv){
 float3 chroma=float3(uv.x,-dot(uv,float2(.2126,.0722))/.7152f,uv.y);
 float hi=max3(chroma.r,chroma.g,chroma.b),lo=-min3(chroma.r,chroma.g,chroma.b);
 float s=S(0,.42,y);
 float sat=mix(.065,1.,pow(s,.64f))*(1-.41*S(.64,.99,y));
 float limit=min((1-y)/max(hi,.0001),y/max(lo,.0001));
 return saturate(y+chroma*min(sat,.949f*limit));
}
kernel void develop(Raw raw T(0),Field halfY T(1),Field mid T(2),Field low T(3),Field far T(4),Field chroma T(5),Raw before T(6),Raw after T(7),Field fm T(8),Field fp T(9),Target out T(10),Field prevL T(11),Field nextL T(12),device atomic_uint *faults B(0),device float* exposure B(1),constant int& k B(2),P){
 float2 q=(float2(p)+.5f)*.5f,z=q+pad;
 float y=readY(raw,int2(p)),h=Y(halfY,z),m=Y(mid,z*.5f),v=Y(low,z/8),b=Y(far,z/32);
 float4 color=chroma.sample(smp,q);
 float weight=0;
 y=blemish(y,z,prevL,nextL,fm,fp,m,h,k,weight);
 h=mix(h,y,.9*weight);m=mix(m,y,.75*weight);
 // Only the head of a severe impulse may borrow luminance. Limit by local slope & polarity.
 float delta=y-h;
 if(k!=3480&&k!=3481&&abs(delta)>.055&&k>0&&k<3591&&abs(k-3560)>1){
  float2 u=fm.sample(smp,z/4).xy,r=fp.sample(smp,z/4).xy;
  float A=readY(before,int2(p)+int2(round(u*2))),Bv=readY(after,int2(p)+int2(round(r*2)));
  float alpha=S(.075,.18,abs(delta))*S(.084,.027,abs(A-Bv))*S(.089,.032,abs(h-.5*(A+Bv)))*S(.057,.18,abs(y-.5*(A+Bv)));
  y=mix(y,.5*(A+Bv),.83*alpha);
 }
 // The camera pauses before the turn. In stationary areas a small
 // high-pass transient can be tested much more stringently here. Use the same
 // image evidence for the diagonal on the carved inscription.
 if(k>=3244 && k<=3409){
   float2 u=fm.sample(smp,z/4).xy,r=fp.sample(smp,z/4).xy;
   float A=readY(before,int2(p)+int2(round(u*2))),Bv=readY(after,int2(p)+int2(round(r*2)));
   float ref=.5*(A+Bv);
   float confidence=S(1.15,.27,length(u)+length(r))*S(.08,.023,abs(A-Bv));
   float impulse=S(.069,.145,abs(y-ref));
   if(k==3380 && p.x>1190 && p.x<2660 && abs(float(p.y)-(.071f*p.x+1153))<38.f){
      confidence=max(confidence,S(.094,.038,abs(A-Bv)));
      impulse=max(impulse,S(.015,.072,y-ref));
   }
   float strength=confidence*impulse;
   y=mix(y,ref,strength);
   h=mix(h,ref,.82*strength);m=mix(m,ref,.6*strength);
 }
 // Isolated oblique scratches on the upper half of the reverse angle,
 // above the crowd. Use both references or leave the mark in the print.
 bool lastWall=k>=3562 && k<3591 && p.y<745;
 bool marketScratch=k>=1182 && k<=1186 && p.y>1060 && p.y<1448 && p.x<1750;
 bool earlySky=k>0 && k<2675 && y>.53 && p.y<525 && color.x<-.046;
 bool hook=k==992 && p.y<450 && p.x>1090 && p.x<1318;
 if(lastWall||marketScratch||earlySky||hook){
   float2 u=fm.sample(smp,z*.25).xy,r=fp.sample(smp,z*.25).xy;
   float A=readY(before,int2(p)+int2(round(u*2))),Bv=readY(after,int2(p)+int2(round(r*2)));
   float ref=(A+Bv)*.5f;
   float confidence=S(2.7,.92,length(u+r))*S(.099,.045,abs(A-Bv));
   float delta=y-ref;
   float impulse=S(.071,.16,abs(delta));
   if(lastWall)impulse=max(impulse,S(.056,.126,abs(delta)));
   if(marketScratch){
       float line=abs(float(p.y)-(.189f*p.x+1098));
       impulse*=S(92,22,line);
   }
   float heterogeneity=abs(Y(prevL,z+u)-A)+abs(Y(nextL,z+r)-Bv);
   float strength=confidence*impulse*S(.157,.05,heterogeneity);
   // Wind-blown debris and emulsion losses stand out against a uniform sky.
   // Require two independently photographed high-key samples at the same site.
   if(earlySky||hook){
      float a=Y(prevL,z),bb=Y(nextL,z);
      float donor=.5*(a+bb);
      float test=S(.053,.015,abs(a-bb))*S(.749,.812,min(a,bb));
      float amount=hook?S(.009,.034,abs(y-donor)):S(.04,.097,abs(y-donor));
      float fixed=test*amount;
      if(fixed>strength){strength=fixed*.981;ref=donor;}
   }
   // A long abrasion may itself capture optical flow. Here the distant skyline
   // holds still after the join. Test the fixed-site, same-polarity residual too.
   if(lastWall && p.y<734){
     float centreA=Y(prevL,z),centreB=Y(nextL,z);
     float residual=y-(centreA+centreB)*.5;
     float fixed=S(.114,.042,abs(centreA-centreB))*S(.057,.154,abs(residual));
     if(fixed>strength){strength=fixed*.947;ref=.5*(centreA+centreB);}
   }
   y=mix(y,ref,strength);
   h=mix(h,ref,.75*strength);m=mix(m,ref,.52*strength);
 }
 // Compression of the extremes is intentionally gentle. Add structure in three bands.
 float detail=.065*clamp(y-h,-.061,.061)+.178*clamp(h-m,-.093,.093)+.167*clamp(m-v,-.099,.099)+.107*clamp(v-b,-.126,.126);
 float open=.047*S(.005,.17,y)*S(.47,.155,y)+.012*S(.03,.33,y)*S(.82,.52,y);
 float l=y+color.z+exposure[0]*S(.02,.155,y)*S(1.,.83,y)+detail*S(.007,.096,y)*S(1.,.87,y)+open;
 l+=.034f*(l-.47f)*S(.015,.12,l)*S(.998,.87,l);
 // The last turn is strongly backlit. Restore some separation in the
 // veiled street but retain the white of the sky and the glare on the rail.
 if(k>=3481){
    float veil=S(.29,.69,b)*S(.785,.53,b);
    l-=.042*veil*S(.07,.27,l)*S(.97,.7,l);
    l+=.037*clamp((l-b)*3,-1.f,1.f)*S(.12,.35,l)*S(.88,.6,l);
 }
 float3 rgb=photographic(clamp(l,.007,.994),color.xy);
 if(!all(isfinite(rgb)))atomic_fetch_add_explicit(faults,1,memory_order_relaxed);
 out.write(float4(rgb,1),p);
}
float3 ycc(float3 rgb){
 float y=dot(rgb,float3(.2126,.7152,.0722));
 return float3(y,(rgb.z-y)/1.8556f,(rgb.x-y)/1.5748f);
}
ushort ten(float l){return ushort(round(64+876*saturate(l)))<<6;}
kernel void master(Field out T(0),device ushort* o B(0),P){
 uint2 q=p*uint2(2,1);uint n=q.y*2880+q.x;
 float3 a=ycc(out.read(q).xyz),b=ycc(out.read(q+uint2(1,0)).xyz);
 float3 c=ycc(out.read(uint2(max(int(q.x)-1,0),q.y)).xyz);
 o[n]=ten(a.x);o[n+1]=ten(b.x);
 ushort2 uv=ushort2(round(512+224*(c.yz+2*a.yz+b.yz)));
 o[n+2880*2160]=uv.x<<6;o[n+2880*2160+1]=uv.y<<6;
}
float3 sampleFilm(Field out,Raw left,float2 q,bool compare){
 if(!compare)return out.sample(smp,2*q).xyz;
 float2 s=q*2.25f;
 if(q.x>=1280){
  s.x-=2880;
  float2 d=float2(.597f,-.597f);
  return (out.sample(smp,s+d)+out.sample(smp,s-d)+out.sample(smp,s+.597)+out.sample(smp,s-.597)).xyz*.25;
 }
 int2 pos=int2(floor(s));float sum=0,wt=0;
 for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
  int2 a=pos+int2(i,j);
  float2 w=saturate(1.625-abs(float2(a)+.5-s));
  sum+=readY(left,a)*w.x*w.y;wt+=w.x*w.y;
 }
 return float3(sum/wt);
}
void h264(Field out,Raw left,device uchar* o,uint2 p,bool compare){
 int w=compare?2560:1440,h=compare?960:1080;uint off=w*h;
 float2 uv=0;
 for(uint j=0;j<2;j++)for(uint i=0;i<3;i++){
  int2 a=int2(p)*2+int2(int(i)-1,j);a.x=clamp(a.x,0,w-1);
  float3 c=ycc(sampleFilm(out,left,float2(a)+.5,compare));
  if(i!=0)o[a.y*w+a.x]=uchar(round(16+219*saturate(c.x)));
  uv+=c.yz*(i==1?2:1);
 }
 uint n=off+p.y*(w/2)+p.x;
 o[n]=uchar(round(128+28*uv.x));o[n+off/4]=uchar(round(128+28*uv.y));
}
kernel void play(Field out T(0),Raw left T(1),device uchar* o B(0),P){h264(out,left,o,p,false);}
kernel void pair(Raw left T(0),Field out T(1),device uchar* o B(0),P){h264(out,left,o,p,true);}
kernel void proof(Field out T(0),device uchar* o B(0),constant int4& a B(1),P){
 float3 sum=0;int s=a.w;
 for(int j=0;j<s;j++)for(int i=0;i<s;i++)sum+=out.read(uint2(a.xy)+p*s+uint2(i,j)).xyz;
 uchar3 v=uchar3(round(saturate(sum/(s*s))*255));int ix=(p.y*a.z+p.x)*3;
 o[ix]=v.x;o[ix+1]=v.y;o[ix+2]=v.z;
}

#elif MARKET_STAGE == 3
// Miles Brothers, 1906. 35 mm source scan courtesy of Prelinger Archives.
// Uncorrected fixed print aperture, color master, exact scan cadence.
#include <metal_stdlib>
using namespace metal;
typedef texture2d<uint,access::read> InputPlane;
kernel void comparisonTimeline(device int *indices [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    indices[i] = 11520 + 3*int(i/2) + 2*int(i%2);
}
// Area integral on the source grid, with independent horizontal and vertical
// sampling phases for left-sited 4:2:2 chroma. Pixel centers at k+0.5.
float aperture(InputPlane t, float2 low, float2 d){
    float2 high=low+d;
    float sum=0;
    int2 lim=int2(t.get_width(),t.get_height())-1;
    for(int j=int(floor(low.y));j<int(ceil(high.y));j++){
        float row=0;
        for(int i=int(floor(low.x));i<int(ceil(high.x));i++){
            float w=min(high.x,i+1.f)-max(low.x,float(i));
            row+=w*t.read(uint2(clamp(int2(i,j),int2(0),lim))).x;
        }
        sum+=row*(min(high.y,j+1.f)-max(low.y,float(j)));
    }
    return sum/(d.x*d.y);
}
kernel void makePair(InputPlane scan [[texture(0)]],InputPlane color [[texture(1)]],
 InputPlane cb [[texture(2)]],InputPlane cr [[texture(3)]],device uchar*dest [[buffer(0)]],uint2 p [[thread_position_in_grid]]){
    bool left=p.x<1280;
    float2 xy=float2(p.x%1280,p.y);
    float v=left?aperture(scan,float2(544,448)+xy*2.475f,float2(2.475f)):aperture(color,xy*2.25f,float2(2.25f));
    dest[p.y*2560+p.x]=uchar(round(clamp(v*.25f,16.f,235.f)));
    if(((p.x|p.y)&1u)==0u){
        uint off=2560*960+(p.y/2)*1280+p.x/2;
        float2 q=xy*float2(1.125,2.25)-float2(.3125,0);
        float2 uv=left?float2(512):float2(aperture(cb,q,float2(2.25,4.5)),aperture(cr,q,float2(2.25,4.5)));
        uchar2 c=uchar2(round(clamp(uv*.25f,16.f,240.f)));
        dest[off]=c.x;dest[off+1280*480]=c.y;
    }
}

#else
#error Invalid MARKET_STAGE
#endif
/* BEGIN palette.txt
base 0 0
warm 0.049 -0.067
ochre 0.091 -0.143
clay 0.148 -0.112
brick 0.18 -0.079
ivory 0.065 -0.139
yellow 0.14 -0.298
blue -0.165 0.172
hayes -0.139 -0.062
haight 0.328 -0.094
castro 0.075 -0.145
gold 0.182 -0.239
green -0.102 -0.037
pine -0.083 -0.01
charcoal -0.024 0.038
navy -0.077 0.115
cobalt -0.094 0.173
aubergine 0.065 0.068
port 0.153 -0.015
red 0.24 -0.059
teal -0.13 0.034
sage -0.039 -0.07
khaki 0.049 -0.105
linen 0.036 -0.068
tan 0.116 -0.143
leather 0.112 -0.074
sorrel 0.197 -0.118
chestnut 0.152 -0.105
umber 0.077 -0.074
felt 0.048 -0.04
wool 0.075 -0.082
plum 0.134 0.039
smoke -0.018 0.031
slate -0.06 0.067
skin 0.162 -0.126
rose 0.187 -0.104
olive 0.024 -0.122
END palette.txt */
/* BEGIN market.txt
# shape  material  ramp frames   k centre-X centre-Y halfWidth halfHeight ...
# Two special perspective tracks. Clock axis, roof, shaft width, plaza.
tower base 0 0 192 76 12 103 48 192 74 12 101 144 191 75 12 101 192 188 81 12 107 217 190 83 12 110 228 190 85 12 111 238 191 88 12 114 248 192 92 13 119 258 193 94 13 120 268 193 94 13 120 278 191 91 13 117 288 188 87 13 113 384 188 82 13 109 480 189 81 14 109 528 188 80 14 107 576 188 78 14 109 624 188 75 14 105 672 187 82 14 111 720 183 85 15 114 768 182 84 15 113 912 181 82 16 113 1008 181 78 16 110 1152 180 77 17 111 1248 179 78 18 113 1392 179 78 19 114 1488 179 76 20 114 1536 180 72 21 111 1632 180 69 22 111 1728 178 71 24 115 1824 179 68 25 115 1920 178 66 27 116 2016 177 62 29 115 2112 176 62 32 118 2208 176 55 35 116 2304 175 48 39 113 2400 175 43 43 113 2496 175 36 49 116 2592 173 25 55 113 2688 171 12 65 115 2784 166 -2 78 116 2880 162 -29 96 118 2976 155 -68 123 128 3024 149 -97 140 134 3072 139 -131 168 151 3120 118 -198 202 174 3168 69 -292 241 212 3180 0 -355 300 245 3481 0 -500 500 300 3482 0 0 0 1 3591 0 0 0 1
# Left and right sky bounds. Slot at frame bottom. Track horizon.
edges base 0 0 131 252 181 96 96 126 249 181 97 192 118 261 174 101 288 116 260 177 101 384 112 264 176 103 480 98 273 178 99 576 97 264 177 102 672 89 245 176 100 768 112 242 175 98 912 127 239 176 103 1056 116 235 172 100 1152 105 232 174 99 1296 64 232 174 100 1440 15 241 176 99 1536 90 243 176 98 1680 102 245 175 99 1824 74 250 173 101 1920 51 271 175 100 2112 0 272 175 100 2208 0 275 175 100 2400 -5 306 175 100 2500 -5 369 174 100 2700 -5 370 181 100 2880 -5 370 163 100 3024 -5 370 157 100 3168 -5 370 99 115 3481 -5 370 80 105 3482 179 306 -145 100 3492 -3 16 -90 106 3504 -8 145 20 103 3519 30 182 142 103 3535 63 236 168 103 3560 64 245 172 103 3561 55 254 174 103 3591 54 257 174 103
# Market Street, moving west wall of shops; glazed bays, brick and painted fascia
brick clay 0 0 24 42 48 45 120 0 41 49 44 260 -38 40 44 48
facade ivory 0 0 84 38 12 39 144 68 39 15 40 288 44 43 18 44 370 17 40 23 42 460 -32 39 30 42
brick brick 0 0 109 44 14 44 144 95 45 21 45 304 65 45 32 48 480 19 46 54 47 650 -52 46 88 46 784 -97 44 80 49
facade ivory 0 0 133 52 6 40 230 118 50 8 42 450 100 46 12 44 550 87 45 16 45 668 71 43 22 46 764 44 42 34 43 840 14 42 47 43 919 -57 42 58 43
brick umber 0 0 147 68 9 25 480 126 57 15 36 650 99 48 21 43 766 84 44 32 48 900 60 44 56 46 1056 -2 45 86 48 1200 -113 47 119 47
brick clay 0 0 159 80 7 14 412 151 74 8 19 700 135 75 10 19 935 114 70 20 21 1216 97 64 35 27 1440 82 56 42 36 1584 51 46 58 46 1712 19 44 74 47 1860 -40 42 112 47 2020 -125 46 136 47 2148 -180 46 172 47
sign hayes 9 493 148 62 6 4 712 133 59 11 5 949 119 52 15 6 1100 106 44 18 6 1230 89 38 29 7 1340 77 28 51 8 1450 40 17 53 9 1560 -8 0 84 11 1615 -31 -16 90 13
roof green 0 0 21 94 18 6 180 -24 91 23 7
facade clay 0 0 340 40 40 43 152 356 40 46 44 312 392 42 57 44 477 456 45 85 48
facade linen 0 0 280 42 19 43 259 293 40 25 43 530 320 40 32 44 750 357 40 56 43 985 415 41 69 45 1120 478 44 80 47
brick clay 0 0 252 53 11 31 432 262 47 12 39 760 275 44 20 41 1040 296 42 26 43 1280 311 41 46 42 1520 347 41 57 42 1750 426 43 82 45 1900 481 40 100 44
facade ivory 0 0 229 72 9 22 432 237 66 12 27 1060 238 60 13 35 1430 244 53 15 36 1620 257 46 18 42 1790 276 46 24 42 1960 317 42 33 42 2115 374 46 54 46 2220 444 46 74 46
# Direction signs, large painted advertising and construction site
sign red 0 0 283 9 9 8 110 291 3 10 7 187 299 -1 11 9 263 314 -8 12 10 325 329 -17 14 11
side umber 0 0 277 75 18 24 230 305 65 26 35 390 342 54 39 45 500 421 49 52 57
roof green 0 0 328 70 17 7 157 359 65 24 8 249 396 61 29 10
sign red 8 707 242 64 4 9 869 242 61 6 12 1056 248 60 9 15 1150 254 53 10 20 1250 261 45 13 22 1344 273 43 15 23 1440 300 26 22 26 1536 328 12 26 34 1600 351 -4 34 41 1693 392 -41 47 45
sign cobalt 7 868 231 65 3 9 1083 234 58 5 12 1280 238 43 6 14 1450 249 28 7 16 1570 256 12 8 19 1665 265 -8 9 24 1730 276 -28 10 27
sign red 6 1235 220 86 5 8 1510 231 75 8 11 1680 241 71 12 14 1824 250 69 10 14 1940 265 65 12 14 2016 270 58 14 14 2064 280 55 16 17 2160 296 45 22 21 2256 314 34 26 24 2335 344 27 30 25 2410 379 21 36 29 2510 432 12 49 35
roof green 10 1180 274 92 9 6 1510 313 81 17 8 1700 353 72 24 9 1800 404 57 41 12
roof port 10 1680 264 93 7 5 1856 290 88 12 7 2040 312 82 15 9 2180 358 74 23 9 2255 409 65 35 11
# First HAIGHT car, and women walking alongside
tram haight 0 0 156 104 10 15 43 148 104 14 20 80 130 104 18 25 96 121 104 24 30 112 101 105 28 37 120 88 105 32 43 128 70 106 38 49 136 49 107 48 57 144 16 106 53 67 152 -28 111 74 81 160 -93 113 95 92
train haight 6 15 170 104 3 11 80 158 107 5 22 112 139 107 11 30 128 119 110 14 43 144 92 111 27 54 160 39 110 36 69 174 -4 110 41 86 188 -38 110 57 91 199 -80 109 61 96
person plum 0 0 239 116 5 13 36 221 116 7 15 74 190 119 8 18 96 165 121 9 20 120 154 126 10 25 139 138 135 12 28 161 107 145 15 34 177 76 157 18 41 189 43 172 20 53 202 1 194 31 59 210 -47 212 41 72
suit plum 5 108 161 135 9 14 142 132 145 10 22 163 101 160 13 27 177 76 177 17 26 192 42 197 22 38 205 -15 213 30 43
person navy 0 0 102 116 6 13 12 77 118 7 17 25 54 116 7 18 42 21 118 8 19 59 -15 122 10 20
bay leather 0 0 343 129 25 22 104 336 121 21 17 230 330 121 24 21 335 337 125 26 24 410 365 146 35 34 441 408 153 38 41
wall linen 0 0 236 108 10 12 146 245 110 15 17 240 263 114 20 24 318 282 119 24 29 365 309 131 30 40 384 341 138 36 46 400 371 147 42 56 422 442 164 51 65
roof pine 0 0 234 95 14 3 196 251 93 19 4 293 271 92 24 5 355 298 89 33 6 395 344 83 46 10 430 430 78 70 12
motor green 0 0 181 125 18 22 44 184 121 15 16 85 186 115 13 16 144 185 111 10 13 235 184 110 8 10 336 185 110 8 10 510 187 109 7 9
motor port 0 0 339 130 18 18 49 291 120 17 18 96 270 117 16 17 120 264 117 17 17 145 251 118 18 18 187 207 121 25 20 208 181 122 26 19 226 139 127 32 22 244 85 131 39 24 255 42 133 42 27 269 -20 136 46 28 280 -76 143 48 30
# Near automobile, runner occludes it
motor green 0 27 407 145 75 56 35 347 141 77 54 47 261 143 76 56 59 160 143 74 54 71 66 141 71 54 82 -25 142 73 52 90 -89 143 74 53
roof khaki 0 25 439 96 72 7 47 277 94 68 7 59 172 94 67 7 71 76 94 66 7 90 -74 94 68 7
cloth tan 2 33 421 113 12 14 41 342 109 12 13 48 291 106 12 14 53 245 104 12 14 59 200 104 12 14 66 131 104 12 14 72 83 104 12 14 83 -18 105 12 14
wheel red 0 26 349 170 13 21 35 284 171 13 19 41 240 171 13 19 48 184 172 13 20 53 149 172 13 20 59 101 169 13 20 66 48 170 11 19 72 0 170 11 18 75 -24 170 11 18
wheel red 0 34 373 180 16 23 41 315 181 16 23 48 262 178 16 23 53 218 179 16 22 59 166 177 15 22 66 108 176 14 22 72 59 177 14 22 84 -33 179 15 23
suit navy 0 29 389 240 23 57 35 336 231 22 44 41 274 227 22 48 47 200 238 26 45 52 125 242 26 47 57 37 249 26 51 61 -37 247 26 53
suit wool 0 29 386 180 28 36 35 334 179 28 34 41 268 174 31 31 47 193 181 29 31 53 100 180 31 33 59 -2 192 32 34 62 -49 192 35 40
hat felt 0 30 378 139 17 14 35 316 146 15 15 41 252 140 16 15 47 173 149 16 15 53 86 148 16 16 59 -24 158 17 17
skin skin 3 34 326 154 6 6 41 260 151 6 5 47 182 158 6 6 53 95 155 6 5 59 -18 169 7 6
# Castro via 26th St. Horse drays and touring car plate 3221
tram castro 10 136 164 107 8 9 214 170 108 8 10 242 171 114 8 9 256 173 119 8.7 9.8 268 172 119 9 10 286 169 113 10 10 324 164 111 12 13 388 150 112 15 19 440 129 113 19 24 468 108 114 23 30 486 86 118 29 38 498 69 119 34 44 509 45 121 41 51 522 13 125 50 63 537 -58 126 65 80 551 -162 126 99 96
train port 5 412 158 110 4 16 475 132 112 7 25 500 109 114 11 36 522 72 121 19 47 542 14 122 29 67 560 -38 130 36 85 581 -85 140 47 91
horse sorrel 5 242 276 128 15 14 302 265 127 18 17 364 278 122 18 17 391 285 130 12 21 428 315 131 17 23 469 351 135 19 25 500 394 146 24 33
cart pine 6 188 154 112 8 10 227 150 116 9 11 242 146 120 10 12 257 145 126 12 14 268 139 126 12 14 278 134 122 14 15 330 92 132 23 31 352 55 142 32 39 374 2 153 42 53 391 -76 161 66 78
horse chestnut 6 187 153 115 5 8 242 144 126 6 10 267 135 131 8 12 323 88 127 14 21 347 44 134 16 26 365 -4 147 21 38 378 -37 162 27 45
bay tan 8 260 195 127 21 14 321 193 135 29 24 380 157 158 34 27 412 119 162 37 29 438 86 166 40 28 465 36 167 43 32 483 -1 178 48 33 512 -74 181 51 39
person navy 7 262 201 108 9 15 335 200 110 10 20 384 166 114 13 21 419 128 111 13 25 440 96 112 14 27 474 33 113 16 32 492 -11 118 18 35 500 -33 124 19 35
motor pine 0 231 442 220 73 88 243 385 216 79 86 256 322 211 73 81 270 277 205 67 81 282 251 197 60 72 303 229 189 55 69 330 220 189 51 65 362 218 187 49 60 400 217 176 44 52 441 214 167 40 46 483 212 162 31 39 531 209 145 24 30 577 202 136 20 23 651 197 126 16 19 825 190 121 9 12
suit charcoal 0 242 365 143 29 24 263 283 128 24 24 284 227 122 17 17 319 204 122 15 13 398 201 118 12 12 473 198 117 9 10 531 202 114 7 9 589 196 112 6 8
suit wool 0 245 414 142 28 24 267 299 129 22 22 286 262 119 21 16 319 237 117 18 14 398 229 117 14 14 473 221 118 10 11 531 214 112 9 8 589 206 109 7 7
paper linen 7 255 339 260 13 7 286 262 228 12 6 319 238 222 12 6 393 224 208 10 5 460 221 190 9 5 576 206 150 6 4
# Horse, hood and child
horse sorrel 0 501 -32 146 24 29 510 4 151 30 28 524 51 166 50 31 537 101 153 55 29 550 146 145 40 32 564 179 130 32 26 578 195 132 26 28 597 185 133 21 23
horse chestnut 0 504 -13 112 15 21 513 44 125 16 22 521 82 129 18 24 530 128 127 17 24 539 151 110 13 23 547 168 113 12 20 556 178 109 10 19 578 206 103 8 16 594 210 107 9 16
cart pine 0 536 -119 154 110 108 547 12 156 114 109 553 38 155 117 105 559 75 154 111 105 565 103 153 95 101 571 146 155 76 99 577 182 156 62 93 579 190 155 61 90 583 184 154 57 87 589 177 153 53 85 595 172 150 52 82 624 179 140 44 65 650 182 139 36 57 686 182 137 30 50 720 178 136 26 47 765 179 131 23 43 822 178 130 20 38 910 180 126 17 32 1035 181 125 15 27 1230 181 121 13 22 1410 180 119 10 18 1622 179 117 9 16 1864 181 118 10 16 2100 185 119 8 12 2440 185 119 7 11 2680 180 119 7 10
front leather 0 536 -119 122 110 74 547 6 127 113 78 553 38 127 109 77 559 73 127 107 76 565 103 125 93 71 571 145 128 72 71 577 181 128 62 64 579 190 129 61 65 583 184 128 55 61 589 177 126 52 59 595 172 127 51 57 602 174 125 49 56 617 177 122 42 47 675 182 116 29 33 722 178 113 24 27 842 179 112 19 20 1040 181 112 14 17 1410 181 110 10 11 1750 181 108 8 10 2060 184 113 7 8 2315 183 111 6 7
suit navy 9 676 188 141 15 10 698 185 134 12 9 736 181 133 11 9 786 181 135 10 9 827 184 132 9 7 930 183 126 7 6 1090 183 124 6 6 1179 183 121 5 5
face rose 5 686 190 135 4 5 692 185 133 4.6 5.6 697 181 130 4.5 5.5 703 181 128 4.5 5.4 716 181 127 4.3 5.3 721 182 127 4.1 5 736 181 126 4 5 746 180 126 3.9 4.6 759 181 130 3.8 4.5 769 183 131 3.4 4.4 782 184 131 3.3 4.5 805 182 128 3.1 4 828 182 127 3 4 850 182 127 3 3.6 880 182 125 3 3.5 910 182 125 2.8 3.5 953 183 124 2.7 3 1012 183 124 2.6 3 1170 183 122 2.4 3
skin skin 6 688 189 144 5 3 721 186 139 5 3 770 184 141 4 2.6 840 184 135 4 2.4 910 184 134 4 2
# CHUTES and HAIGHT STANYAN
tram hayes 6 829 152 111 13 16 882 142 113 16 21 929 119 113 23 29 951 100 116 28 36 960 87 117 31 40 970 72 120 35 43 981 47 121 43 51 990 14 126 51 61 1000 -39 131 67 74 1010 -141 140 97 93
train hayes 5 930 145 111 5 21 960 129 118 10 32 980 105 120 15 44 996 67 122 24 51 1010 25 128 31 70 1025 -38 130 41 88 1034 -85 135 49 102
tram haight 6 955 151 111 13 18 1015 140 111 17 22 1050 125 112 20 26 1082 108 114 26 33 1103 85 117 31 40 1114 64 118 37 47 1125 38 119 44 55 1134 7 123 52 63 1145 -52 126 64 76 1154 -130 130 87 92
train haight 6 1020 159 111 4 14 1090 138 115 8 27 1125 93 117 14 41 1145 45 120 29 66 1160 0 126 34 82 1177 -56 130 42 92
tram blue 6 1082 156 112 11 13 1137 151 111 14 17 1164 140 112 14 20 1184 131 113 16 23 1199 121 114 19 26 1214 107 115 23 30 1224 95 116 26 34 1234 77 117 31 41 1244 53 119 37 48 1254 20 122 46 56 1264 -32 125 59 72 1274 -121 129 86 105
train blue 6 1170 155 111 5 17 1214 140 112 6 28 1240 117 114 10 38 1260 80 119 22 54 1278 25 121 35 71 1296 -55 124 53 92
horse chestnut 8 716 348 129 12 20 800 328 124 14 17 891 274 115 14 13 984 238 111 11 10 1020 231 112 10 11
cart pine 7 761 100 120 15 18 817 80 117 16 22 847 55 119 20 25 864 39 118 20 28 882 15 119 23 28 900 -22 121 32 35 926 -69 133 39 41
horse umber 6 774 72 122 9 15 815 45 125 11 18 842 24 130 13 19 864 9 132 18 24 885 -24 135 20 27 899 -56 139 21 29
horse umber 6 846 141 121 8 11 864 109 122 9 11 886 79 123 10 13 915 49 125 11 18 928 32 127 11 18 945 1 132 14 21 964 -39 137 18 28
horse sorrel 7 864 113 119 10 14 921 67 120 17 20 940 34 126 19 23 971 -21 132 26 30 983 -45 139 31 36
horse linen 5 972 143 112 6 11 992 132 119 8 14 1004 119 118 9 14 1046 90 120 12 14 1080 71 127 14 16 1100 40 129 20 21 1116 2 132 22 24 1137 -37 139 25 26
motor green 0 1055 419 165 52 61 1077 363 158 55 58 1101 310 154 55 56 1120 264 153 56 54 1137 221 153 55 55 1150 180 152 55 54 1161 133 151 55 54 1175 70 152 54 55 1193 -19 154 54 54 1205 -72 155 56 55
roof khaki 0 1057 412 103 53 7 1100 315 102 50 7 1133 236 102 50 7 1154 170 101 49 7 1173 88 101 50 6 1190 1 102 50 7 1203 -69 105 53 8
person wool 0 1086 369 141 18 43 1100 341 139 17 44 1123 287 141 17 42 1140 241 143 17 44 1152 196 144 16 45 1164 144 144 16 46 1180 69 145 18 48 1197 -20 148 18 50
# Flat bed, cyclists and driver
side warm 8 830 208 117 10 8 1040 221 126 15 10 1230 238 131 18 11 1340 264 140 25 15 1430 295 155 32 17 1484 342 167 45 22 1514 411 188 56 31
paper smoke 7 1037 216 117 5 6 1251 235 116 6 8 1392 262 114 9 10 1450 296 111 10 12 1490 335 107 12 14 1515 370 110 13 16 1530 393 114 16 16
person navy 6 1332 131 118 6 14 1420 104 119 7 16 1475 76 128 9 21 1490 58 130 10 23 1504 25 135 14 28 1519 -18 140 16 34
horse leather 8 1445 327 140 16 23 1511 300 135 20 24 1550 274 138 22 26 1606 283 135 24 28 1660 324 140 28 30 1705 397 154 36 38
horse chestnut 6 1558 197 125 28 22 1576 119 130 37 24 1590 53 138 43 27 1605 -37 144 53 28
bay tan 6 1562 270 127 28 19 1580 187 135 38 24 1596 95 139 43 29 1611 -6 148 54 34 1621 -76 154 57 34
# HAYES car 226, pale car 16 and United Railroads horse car 38
tram hayes 10 1480 164 111 8 12 1580 154 113 11 15 1640 144 111 15 19 1680 130 111 18 23 1710 111 115 24 29 1726 90 117 30 39 1736 69 119 35 46 1747 43 120 41 50 1758 -1 124 54 64 1770 -80 131 73 82 1778 -164 139 105 107
train hayes 6 1650 159 110 4 16 1710 140 113 7 22 1740 112 115 12 38 1756 76 118 21 51 1770 43 121 31 65 1791 -28 125 43 79 1804 -92 130 56 88
horse chestnut 8 1760 63 122 23 15 1811 66 124 22 16 1843 80 128 24 20 1895 131 134 31 23 1920 165 136 39 24 1950 201 137 37 26 1975 227 142 31 32 1994 223 151 28 31
group green 5 1760 9 119 37 22 1811 7 121 36 23 1850 20 123 42 26 1890 43 125 54 32 1920 67 124 69 41 1935 82 124 75 45 1954 115 125 85 49 1977 154 125 95 62 1995 195 126 99 68 2016 257 130 87 87 2029 298 135 85 101 2042 339 139 86 112 2053 382 136 83 126 2078 445 137 94 136
light linen 6 1802 9 99 34 6 1870 24 97 45 6 1930 76 91 70 8 1970 150 82 85 9 2000 201 73 82 10 2016 245 67 68 11 2030 292 53 71 10 2065 438 20 94 13
light warm 6 1800 14 135 31 5 1860 29 138 39 6 1930 81 150 63 6 1968 151 165 76 11 2000 171 185 53 21 2030 285 209 70 26 2050 377 223 78 31
tram blue 10 1660 163 113 8 12 1715 153 111 12 17 1740 144 112 15 19 1764 135 113 16 21 1776 129 114 17 24 1789 116 115 22 28 1804 99 116 27 35 1814 83 117 32 41 1824 60 118 39 47 1834 23 120 47 56 1844 -30 123 59 70 1854 -112 127 82 95
train blue 6 1747 162 109 4 16 1810 130 116 10 28 1834 94 117 19 46 1852 42 119 30 56 1872 -33 130 49 77 1887 -106 135 58 99
# 4867 moves out on the right. Second automobile crosses the rails
motor port 0 1495 485 244 151 133 1505 364 231 143 117 1512 259 219 115 104 1520 225 204 95 89 1533 222 197 74 78 1550 211 183 54 62 1574 202 169 47 53 1623 213 157 38 44 1670 205 151 32 35 1701 238 144 29 30 1735 264 139 24 26 1792 302 133 22 24 1836 339 129 20 22 1870 382 121 22 22
suit charcoal 0 1502 384 114 43 26 1513 266 108 34 25 1530 241 108 23 18 1550 227 108 20 17 1580 216 111 16 15 1625 225 111 14 13 1670 215 114 11 10 1698 241 115 9 10 1740 270 113 9 8 1830 349 111 8 7
motor pine 0 1865 409 143 55 21 1885 351 144 50 22 1900 309 147 57 24 1920 239 147 63 26 1930 206 148 73 29 1945 121 152 81 34 1956 43 158 89 39 1968 -59 163 101 42 1978 -156 168 115 42
person wool 0 1872 376 121 11 16 1890 328 120 11 16 1920 239 121 13 19 1930 205 119 13 19 1945 120 121 15 22 1956 44 122 17 23 1965 -26 125 19 26
face skin 0 1878 357 113 3.5 4 1900 310 111 4 4 1920 236 111 4 5 1930 205 111 4 5 1945 120 110 5 6 1956 44 109 6 7 1965 -25 109 7 8
person navy 6 2007 215 123 6 14 2030 183 129 7 17 2052 125 136 8 19 2074 50 141 10 22 2093 -23 149 13 30
# Wet paving, next cars, HAIGHT 157
glass smoke 12 2080 309 202 14 24 2190 305 204 25 56 2330 299 209 18 57 2440 316 204 26 65 2565 365 210 28 69 2630 425 228 41 82
motor port 0 2105 390 155 42 44 2120 344 145 33 37 2148 305 137 26 31 2196 279 129 21 25 2240 260 124 15 19 2300 243 123 14 17 2390 229 119 12 14 2530 232 119 9 11
horse sorrel 5 2140 81 121 10 14 2190 57 125 14 17 2228 23 131 17 20 2259 -24 139 24 26
tram haight 9 2165 155 112 9 12 2220 149 111 13 18 2275 139 113 17 22 2290 135 108 16 21 2305 126 109 19 24 2320 115 110 22 28 2330 106 111 25 31 2340 88 111 30 37 2350 64 114 37 45 2355 48 114 42 49 2360 29 116 46 55 2370 -24 121 65 71 2380 -120 126 92 96
train haight 6 2264 157 113 4 16 2320 143 114 6 22 2345 119 114 10 35 2362 96 115 19 48 2384 38 119 34 71 2392 -19 124 44 83 2397 -65 128 49 93
side warm 7 2177 287 114 14 12 2264 315 115 25 18 2320 345 113 30 19 2367 383 112 36 22 2420 433 111 42 25
horse leather 7 2251 267 130 19 14 2335 300 129 21 17 2408 345 134 35 20 2450 400 143 39 26
motor green 0 2211 457 192 96 111 2228 345 184 91 96 2240 276 182 87 96 2251 211 177 72 90 2262 160 168 65 82 2273 108 156 62 77 2284 75 150 54 72 2295 36 146 48 64 2306 -10 141 44 56 2321 -70 138 38 49
roof khaki 0 2214 464 106 84 11 2230 351 102 81 11 2242 282 102 74 10 2262 162 101 66 10 2285 74 98 57 8 2301 8 98 45 8 2315 -47 99 39 6
suit wool 0 2231 384 167 32 69 2240 319 162 29 65 2250 248 159 25 62 2262 179 158 22 61 2274 119 153 22 56 2285 81 148 19 53 2296 37 141 18 48 2313 -41 137 13 41
horse chestnut 9 2380 170 121 14 10 2416 113 125 18 13 2455 43 131 20 19 2480 -29 137 24 22
bay tan 10 2377 211 118 16 17 2417 147 121 18 20 2458 69 124 20 22 2490 -29 128 24 26
motor pine 0 2327 417 167 50 49 2350 370 156 48 45 2373 330 147 43 40 2398 263 144 43 38 2425 203 143 38 36 2450 163 142 34 34 2470 131 141 31 34 2500 84 138 29 31 2526 69 137 29 30 2545 88 136 32 29 2560 115 135 32 28 2580 162 133 34 27 2591 195 135 31 25 2610 241 132 29 22 2632 297 127 25 20 2651 335 125 23 19 2675 377 124 23 18
motor port 5 2475 259 118 24 11 2515 233 120 30 15 2542 179 124 34 17 2560 140 126 33 17 2580 71 130 40 20 2593 19 133 43 21 2607 -61 140 51 26
person navy 4 2555 345 131 8 17 2592 305 134 9 20 2611 313 135 9 21 2644 359 136 11 23 2663 389 144 13 25
motor port 0 2625 -101 158 86 33 2635 -44 160 91 36 2646 28 161 91 36 2657 114 163 97 36 2668 222 169 111 41 2679 312 172 108 49 2690 389 180 97 55 2704 485 180 91 63
suit navy 0 2630 -17 120 20 19 2645 82 121 20 21 2657 161 122 24 22 2668 267 123 25 26 2681 359 124 27 27 2689 416 126 29 28
# End of the crossing and ferry plaza
glass slate 7 2490 178 75 19 24 2694 170 70 34 29 2840 168 57 49 35 2925 158 42 58 41 3030 144 14 80 61 3130 106 -49 123 94 3196 23 -130 177 126
person navy 4 2673 223 129 5 13 2695 175 131 6 14 2719 117 134 7 18 2740 79 139 8 21 2760 31 146 10 24 2778 -23 157 11 27
person umber 5 2696 18 132 8 19 2731 101 136 8 22 2750 128 139 10 23 2778 176 145 12 25 2807 245 146 13 29 2830 302 149 15 30 2855 365 151 16 33 2870 411 156 18 35
person navy 5 2727 79 134 9 20 2748 135 138 10 22 2771 158 144 11 27 2784 190 150 13 32 2802 238 152 14 32 2815 278 152 15 32 2834 344 158 16 37 2848 389 164 19 42
face skin 6 2750 138 121 3 4 2775 165 124 3 4 2784 191 130 4 4 2802 238 130 4 5 2820 294 130 4 5 2842 370 132 5 6
# Transit cars 33 and 205
tram hayes 8 2821 138 112 12 18 2850 125 112 18 26 2875 116 119 22 29 2900 94 115 28 38 2928 61 117 36 45 2952 37 118 40 49 2978 17 120 46 55 3008 -32 125 57 67 3036 -107 134 78 95
train hayes 6 2890 148 119 8 23 2933 115 121 11 32 2978 82 122 24 53 3019 47 124 36 62 3050 15 126 46 73 3073 -23 124 54 86 3092 -68 122 62 94
tram blue 6 2465 164 112 7 10 2592 155 110 10 14 2688 147 111 12 16 2740 137 112 14 19 2760 131 113 16 20 2780 121 114 19 24 2795 114 114 21 26 2810 106 114 24 30 2820 100 114 27 34 2832 91 115 31 39 2845 71 118 39 47 2856 48 119 44 52 2866 16 120 53 63 2875 -9 122 60 72 2887 -56 124 72 92 2897 -111 126 88 105
train blue 6 2786 151 112 6 18 2837 126 117 9 29 2855 109 118 16 39 2874 71 118 29 48 2898 10 122 44 67 2923 -51 123 59 84 2937 -95 125 62 99
# People's Express horse and box
paper linen 6 2777 314 124 13 18 2810 258 122 17 19 2846 225 125 22 21 2880 145 133 28 33 2913 8 141 30 32
side port 6 2772 387 110 26 22 2808 331 107 29 23 2839 307 108 31 26 2845 299 107 33 27 2865 264 108 40 28 2890 193 108 46 29 2910 97 110 51 31 2925 26 113 55 34 2946 -100 119 64 37
paper warm 6 2772 387 100 22 15 2808 333 99 23 15 2845 304 102 26 17 2865 271 102 29 19 2890 191 102 32 21 2910 97 104 35 22 2925 28 107 39 26 2946 -104 112 43 29
# runner in tweed
suit slate 7 2544 258 131 4 9 2670 203 131 6 12 2730 183 131 6 11 2780 182 138 8 16 2810 226 137 8 18 2840 255 141 9 19 2857 285 143 11 21 2873 295 144 11 22 2893 284 144 12 22 2918 269 148 12 23 2952 261 151 13 25 2980 249 151 13 28 3007 223 148 12 28 3036 194 148 12 25 3068 186 157 12 27 3092 161 175 14 32 3120 144 196 15 41 3150 95 228 18 55 3183 70 237 22 66 3200 60 236 26 67 3215 43 236 34 77 3228 12 257 42 78 3242 -61 281 51 87
cloth khaki 4 2545 257 126 4 6 2665 211 129 6 8 2725 183 125 6 8 2780 182 132 8 11 2810 226 130 8 11 2841 255 130 9 12 2863 290 130 11 14 2884 288 130 11 14 2928 267 132 12 13 2968 258 133 12 16 2980 249 136 12 18 3007 224 135 11 16 3035 194 134 12 16 3057 184 141 12 15 3072 184 145 12 16 3093 163 154 13 18 3112 148 162 14 19 3123 137 166 15 20 3144 98 177 18 22 3168 89 182 23 26 3192 60 193 25 29 3204 60 205 30 35 3217 42 218 34 41 3224 18 232 37 45 3237 -46 259 42 54
# Officer and newspaper vendor, pedestrian approaching the trolley
person navy 6 2891 166 129 7 16 2940 137 130 8 20 2985 111 139 9 27 3024 102 148 11 36 3044 88 155 13 44 3060 54 174 16 53 3073 17 188 19 65 3084 -34 213 26 76
face skin 5 2960 121 122 3 3 2990 110 121 3 4 3024 104 122 4 4 3045 86 123 4 5 3060 52 132 5 6 3072 23 142 6 7 3081 -18 155 7 9
person umber 7 2940 157 135 8 17 2991 134 143 10 23 3024 127 153 12 30 3048 111 158 13 34 3062 85 179 16 48 3073 59 191 18 58 3085 4 212 23 72 3093 -44 227 25 83
face skin 8 2962 144 123 3 4 3023 126 128 4 4 3050 108 131 4 5 3063 83 141 5 6 3073 60 151 6 7 3083 13 165 7 8 3090 -23 176 8 9
person charcoal 5 2885 277 145 11 26 2955 285 149 14 33 2978 297 173 17 46 2995 322 187 21 56 3012 345 216 25 73 3022 332 223 31 94 3028 321 229 36 105 3034 319 244 44 114 3045 387 270 49 131 3050 435 301 51 153
face skin 4 2970 289 129 4 5 2984 304 132 5 6 2996 325 136 6 7 3005 347 142 7 9 3019 343 148 9 10 3024 325 149 9 11 3029 317 155 11 14 3034 318 161 13 16 3040 345 171 14 18 3048 402 187 15 20
skin skin 6 2998 311 184 4 6 3016 326 210 6 8 3024 306 217 6 8 3032 291 239 8 11 3043 332 272 10 14
skin skin 5 2998 339 183 4 6 3016 370 212 6 8 3024 352 220 6 9 3032 352 242 8 11 3043 399 271 9 14
# Dappled grey team, Eureka wagon
paper smoke 0 2905 423 157 56 28 2919 327 160 59 32 2936 174 183 80 34 2949 30 193 84 39 2962 -114 211 90 45
paper linen 0 2903 379 130 25 28 2918 261 142 35 31 2935 93 150 38 32 2949 -51 159 44 38
side green 0 2931 551 192 152 40 2947 357 193 152 41 2960 209 197 167 43 2975 -16 211 174 48 2991 -266 233 184 55
roof warm 0 2932 550 174 157 11 2948 369 171 150 12 2960 242 177 137 13 2975 34 188 144 15 2992 -238 206 172 18
suit navy 0 2933 394 99 22 46 2944 283 93 23 43 2952 191 91 23 43 2962 64 89 25 46 2972 -74 86 27 49
face rose 1 2934 372 73 7 8 2944 277 68 8 9 2952 185 66 7.5 7 2958 109 64 7.4 7 2960 83 63 7.5 7 2962 57 62 8 8 2968 -28 58 9 11
# Cars at the entrance. The second car races across the foreground.
motor green 6 2980 343 126 22 16 3028 282 137 36 25 3050 243 145 50 29 3069 146 151 64 33 3083 51 152 78 34 3101 -88 162 91 40
motor port 0 3083 649 232 245 108 3090 444 227 235 107 3096 314 220 209 106 3101 181 216 208 104 3106 9 219 206 105 3112 -191 225 204 109 3117 -382 237 215 115
roof khaki 0 3085 630 81 204 17 3090 464 79 196 17 3096 293 76 169 16 3101 136 73 173 18 3106 -21 70 168 19 3113 -262 71 184 20
suit charcoal 0 3090 467 149 37 52 3097 227 149 40 57 3102 70 145 44 53 3107 -85 144 48 59
# Close view of the clock and entrance
glass slate 8 2940 158 88 19 21 3030 150 76 26 27 3110 123 54 40 37 3155 93 26 55 58 3191 29 -28 80 80 3213 -24 -66 106 88
glass slate 10 3090 300 41 69 52 3160 320 49 60 64 3224 343 57 57 62 3270 366 70 40 68 3416 367 76 31 79 3426 465 71 38 80
light linen 8 3100 305 123 79 31 3164 317 134 61 39 3220 351 139 56 42 3294 364 150 37 63 3410 371 152 37 66 3427 445 155 34 68
# people to the left of the entrance
person pine 5 3080 77 146 7 19 3100 67 155 8 22 3120 51 164 11 30 3140 30 173 13 36 3160 3 181 18 46 3175 -39 197 23 59
face skin 5 3108 59 137 3 4 3129 48 136 4 5 3140 33 137 4 5 3156 11 139 5 6 3165 -12 141 6 6
cloth sage 5 3104 46 159 10 19 3120 28 170 12 28 3140 13 177 16 34 3156 -14 192 20 41 3164 -44 205 23 50
# Boy holding papers, and smiling man turning back
suit navy 5 3113 146 148 8 21 3140 127 168 11 32 3160 121 178 14 38 3172 91 186 17 43 3185 53 205 20 51 3192 38 216 23 57 3200 19 229 28 66 3210 0 238 32 74 3223 -48 256 43 96
face rose 4 3129 136 134 3 4 3142 125 133 4 5 3156 123 137 4 5 3160 118 138 4 5 3165 112 138 4 6 3168 106 140 4 6 3174 90 142 5 6 3178 78 145 4 6 3184 62 147 3 4 3188 51 151 3 4 3192 39 155 7 8 3199 19 160 9 9 3206 9 165 10 11 3214 -9 174 12 13 3220 -35 183 14 16
paper linen 6 3129 139 154 5 8 3157 125 159 7 13 3175 90 169 9 16 3192 51 190 12 21 3200 24 211 17 19 3211 4 226 19 23 3225 -40 238 24 25
suit wool 4 3146 93 173 22 25 3160 90 176 25 27 3168 84 180 24 28 3173 79 181 25 28 3180 71 183 25 30 3190 61 188 23 33 3198 61 199 25 36 3205 59 207 28 36 3212 50 223 30 40 3216 45 234 34 44 3222 28 249 38 49 3228 7 255 40 52 3236 -32 269 51 56 3243 -73 284 59 63
hat felt 4 3160 91 140 11 8 3182 69 143 14 10 3192 52 145 14 11 3200 56 151 16 11 3207 54 154 17 11 3216 40 167 18 13 3223 20 174 20 13 3233 -30 181 24 16
face skin 3 3189 49 157 6 8 3192 48 158 8 8 3195 54 160 8 9 3199 55 162 9 9 3203 55 164 10 10 3209 54 170 10 11 3216 41 182 11 12 3222 23 192 12 14 3227 5 201 14 15 3233 -26 214 15 16
skin rose 3 3194 52 210 5 7 3200 57 211 6 7 3205 63 221 6 7 3210 62 237 7 8 3216 53 255 7 9 3225 32 281 8 11
skin skin 2 3194 48 227 4 6 3198 46 235 5 8 3202 47 245 6 9
# Waiting group at right. Top hat, two women and a smaller figure.
person charcoal 5 3082 219 138 7 18 3115 229 153 10 25 3140 232 169 15 36 3156 244 177 18 43 3170 246 182 20 51 3185 239 208 24 64 3196 250 222 30 72 3204 291 237 33 83 3212 328 251 36 89 3227 408 276 43 102
face skin 5 3134 229 137 3 4 3140 230 138 4.6 5 3152 242 142 4 5 3160 247 144 4.8 6 3165 253 144 5 6 3169 255 146 5 6 3173 254 149 5 6 3176 250 152 5 6 3180 244 156 6 7 3188 238 160 7 8 3192 242 164 7 8 3198 260 169 7 9 3200 270 170 8 8 3204 295 174 8 9 3210 318 181 10 11 3213 332 185 10 11 3216 348 194 11 12 3223 385 208 12 14
skin rose 4 3188 219 198 5 5 3192 227 203 5 6 3196 237 216 5 6 3200 245 229 6 7 3204 263 244 6 7 3209 321 267 7 8
skin skin 4 3183 262 192 5 6 3188 249 197 5 6 3192 248 212 6 6 3196 256 221 6 6 3200 274 229 6 7 3204 303 241 6 7 3210 342 259 7 8 3218 385 280 9 10
person plum 6 3100 252 142 8 20 3120 250 159 11 27 3140 255 173 16 36 3156 283 185 20 45 3174 281 199 25 58 3180 282 212 29 61 3192 323 232 36 70 3200 358 245 39 79 3213 434 265 54 93
face skin 6 3112 249 138 3 4 3140 255 141 4 5 3156 282 147 5 6 3174 284 155 6 7 3180 293 162 7 8 3187 312 169 7 9 3192 330 177 8 10 3198 353 183 9 11 3206 386 191 10 12
skin rose 6 3160 280 169 3 4 3180 295 181 4 5 3192 329 200 5 6 3201 363 218 7 8
person aubergine 6 3100 268 142 8 20 3120 268 159 11 26 3140 282 174 15 36 3158 306 184 22 44 3178 340 207 25 60 3194 400 224 37 79
face rose 6 3114 260 140 3 4 3140 272 142 4 5 3152 295 149 4 6 3157 304 151 5 6 3163 312 153 5 6 3168 324 154 5 6 3173 333 158 6 7 3181 341 166 6 8 3193 390 181 9 12
person charcoal 6 3106 198 152 8 17 3140 206 174 11 30 3156 217 188 13 34 3176 204 208 17 45 3192 201 225 21 55 3206 210 247 24 65 3217 228 265 27 70 3237 260 314 33 85
face rose 6 3117 200 144 3 4 3140 204 150 4 5 3152 215 155 4 5 3161 217 158 4 6 3167 215 161 5 6 3174 208 166 5 6 3180 202 171 6 7 3192 199 183 6.6 6.5 3200 204 194 7 7 3206 211 201 8 9 3216 225 218 9 10 3226 241 235 10 11 3241 256 274 11 12 3247 271 309 13 14
# Flowered hat
suit navy 7 3111 188 153 9 21 3140 186 175 16 31 3156 192 186 20 38 3169 185 197 23 46 3180 171 214 25 53 3192 165 226 27 57 3200 164 237 28 58 3216 176 268 34 64 3225 209 295 37 74 3232 262 315 40 81 3245 379 331 47 90
face skin 4 3111 184 134 3.5 4 3140 186 140 4 5 3152 192 144 4 5 3156 195 146 5 6 3161 193 148 5 6 3167 189 149 6 7 3175 177 155 6 7 3180 170 158 6 7 3186 167 162 6.4 7 3192 163.9 169 5.9 7 3196 164 174 6.5 7.3 3200 164.8 178 7.4 8.2 3205 166 183 8 10 3211 171 192 9 11 3216 181 205 10 12 3224 208 230 11 13 3233 278 253 13 15 3244 379 282 16 19
paper ivory 6 3111 185 129 6 3 3140 185 134 8 4 3156 194 138 10 4 3169 188 141 11 5 3180 170 146 13 5 3192 161 155 15 5 3200 161 162 16 5 3210 169 176 18 7 3216 179 188 22 8 3225 213 209 27 10 3232 266 228 28 10 3246 402 252 35 12
skin skin 6 3171 185 184 4 4 3180 177 198 5 6 3192 169 216 6 6 3200 174 225 6 7 3210 186 247 7 8 3220 212 279 8 8
# Colonnade, guard, white beard in moving air
wall base 9 3164 204 139 34 31 3200 207 150 42 35 3240 215 168 47 40 3280 227 177 53 46 3315 236 182 59 45 3408 236 183 59 45 3417 239 183 59 45 3421 291 183 59 45 3426 392 183 59 45 3429 471 183 59 45
suit navy 7 3270 75 188 10 26 3288 94 194 14 27 3312 99 195 14 28 3408 99 195 14 28 3417 102 195 14 28 3422 158 195 14 28 3426 260 195 14 28 3430 411 195 14 28
face skin 7 3278 89 162 4 5 3294 96 163 4 5 3312 100 164 4 5 3416 100 164 4 5 3425 247 164 4 5
suit felt 8 3198 124 188 11 20 3220 135 205 14 29 3240 122 220 15 38 3270 119 229 18 40 3312 120 233 21 40 3409 120 233 21 40 3418 124 233 21 40 3426 287 233 21 40
face rose 5 3212 132 174 4 5 3216 132 174 4 5 3222 134 177 5 6 3240 115 188 5 6 3264 115 192 6 6 3310 118 201 6 6 3407 118 201 6 6 3417 120 201 6 6 3424 227 201 6 6
paper base 6 3220 129 186 6 7 3240 117 194 8 9 3282 122 206 9 9 3330 122 207 9 10 3404 125 208 10 10 3417 124 208 10 10 3425 252 208 12 12
person navy 0 3285 -48 270 24 56 3297 138 272 23 56 3303 204 274 21 59 3310 313 278 21 57 3318 429 276 24 58
glass teal 0 3448 -243 98 129 96 3460 -15 99 124 93 3465 119 100 99 95 3471 211 99 101 94 3478 303 98 95 91 3480 329 99 90 85
person navy 0 3466 -8 223 15 40 3474 185 218 17 44 3480 263 211 17 45
# Counterlight after camera turns. Independent tracks after the splice.
brick clay 0 3481 89 44 87 46 3493 177 44 87 46 3502 270 46 73 47 3513 387 46 73 47 3525 490 46 81 47
motor green 0 3481 29 141 32 35 3491 130 141 33 35 3506 259 139 29 34 3522 337 139 28 33 3533 379 139 27 30 3545 408 139 26 30
tram yellow 0 3481 286 151 33 34 3492 376 153 33 36 3499 454 153 33 34
person plum 0 3481 184 151 11 37 3494 303 154 12 33 3509 397 148 13 29
person navy 0 3481 232 156 12 38 3494 354 156 13 35 3502 443 148 15 32
sign red 0 3491 25 32 9 37 3502 143 34 10 38 3514 227 34 12 39 3530 266 35 12 39 3560 285 36 13 39 3561 280 32 14 40 3591 281 32 14 40
sign pine 0 3516 -7 14 33 14 3530 9 13 33 14 3560 22 13 34 14 3561 21 13 34 14 3591 20 13 34 14
tram haight 0 3498 -33 119 31 37 3505 40 118 31 37 3511 85 116 29 37 3519 116 116 28 37 3528 150 115 27 35 3535 165 115 27 35 3546 171 114 27 35 3560 172 114 26 35 3561 173 107 13 18 3591 172 106 13 17
group green 5 3513 -33 129 16 26 3527 -1 129 17 26 3542 10 129 17 28 3560 17 129 18 28
person charcoal 0 3483 -8 151 10 31 3493 40 153 10 31 3500 67 152 10 31 3509 112 154 10 32 3520 134 155 10 33 3534 161 158 10 33 3560 170 159 10 33
person navy 0 3501 -29 160 10 32 3510 61 159 11 31 3525 136 157 10 31 3534 168 156 10 31 3546 184 157 9 31 3560 186 157 9 31
face rose 4 3511 86 136 3 4 3524 135 135 4 4 3532 161 134 4 4 3542 173 135 4 4 3560 174 134 4 4
person navy 0 3514 -34 241 33 85 3519 112 239 30 85 3525 216 238 29 81 3530 267 236 29 80 3538 341 236 28 78 3546 419 242 27 77
face skin 0 3514 -26 185 12 11 3519 120 185 12 12 3525 221 184 11 12 3531 279 187 11 11 3536 331 188 11 11 3542 390 189 10 11
person wool 0 3514 -11 276 21 55 3519 148 271 18 57 3528 284 278 17 51 3535 361 265 16 49 3541 408 259 16 49
face rose 0 3514 -7 226 9 9 3519 152 230 9 10 3528 285 242 9 9 3536 377 226 9 9
person pine 0 3537 -15 196 15 40 3542 13 185 13 36 3550 46 177 11 32 3560 77 166 10 30
suit umber 0 3536 368 205 29 57 3541 316 202 29 58 3549 257 202 28 58 3558 204 204 27 57 3560 196 202 26 56
face skin 0 3536 342 172 10 12 3540 307 159 10 12 3545 262 164 10 11 3553 220 158 10 11 3560 184 161 10 11
paper linen 0 3537 354 226 32 24 3543 303 223 33 25 3551 253 224 32 24 3560 205 220 31 23
# After join. Waving boy, small boy, passer with newsprint, smiling boy on right
motor green 0 3561 302 140 12 16 3573 326 144 15 17 3591 391 151 19 21
person navy 0 3561 185 139 7 19 3591 187 140 7 20
suit umber 0 3561 173 178 12 28 3573 170 180 12 29 3591 169 185 13 31
face rose 0 3561 173 149 5 6 3574 170 149 5 6 3591 169 153 5 6
suit navy 0 3561 205 184 17 38 3578 208 185 17 37 3591 212 187 18 38
person navy 0 3561 205 204 18 65 3578 208 204 18 65 3591 212 205 18 65
face skin 0 3561 205 149 7 7 3576 209 150 7 8 3591 212 153 7 8
skin skin 0 3561 237 121 4 5 3576 243 124 4 5 3591 258 124 4 5
skin skin 0 3561 180 128 4 5 3576 182 132 4 5 3591 187 132 4 5
suit umber 0 3561 137 210 25 51 3568 119 211 24 50 3576 101 216 23 48 3580 118 207 25 48 3586 141 204 25 53 3591 157 205 24 56
hat felt 0 3561 122 151 15 10 3569 108 155 14 11 3577 98 154 13 11 3580 112 143 13 10 3588 136 142 13 10 3591 149 147 13 10
face skin 0 3561 119 166 10 10 3569 107 168 10 11 3575 97 167 7 7 3578 99 173 8 9 3579 104 172 8 10 3580 109 166 8 10 3581 111 155 9 11 3583 124 144 8 10 3585 137 155 9 10 3587 146 159 9 10 3591 162 160 10 11
paper linen 0 3561 154 234 36 22 3569 115 229 36 22 3576 99 227 36 22 3581 119 213 36 21 3586 148 218 35 22 3591 159 223 34 22
suit navy 0 3561 246 230 26 48 3570 274 231 28 47 3584 316 232 28 49 3591 341 232 29 50
face rose 0 3561 243 178 11 13 3565 253 178 12 13 3571 278 178 11 13 3577 298 180 12 13 3585 318 179 12 13 3591 340 183 12 13
skin skin 0 3561 233 156 7 5 3568 254 156 7 5 3574 275 156 7 5 3578 284 158 7 6 3579 288 158 7 6 3580 293 161 7 6 3581 279 166 7 6 3582 265 185 6 6
paper linen 0 3561 259 224 12 20 3571 285 222 13 21 3581 316 223 13 21 3591 350 228 13 21
suit charcoal 0 3578 371 184 15 36 3585 341 185 14 37 3591 320 186 15 36
face skin 0 3577 362 163 7 8 3580 353 162 7 8 3585 335 164 7 9 3591 319 167 8 9
suit charcoal 0 3576 -28 241 25 49 3582 20 243 26 51 3591 34 240 28 53
skin skin 0 3561 250 249 7 6 3571 289 253 7 6 3581 315 264 7 6 3591 349 277 7 6

bay umber 4 2559 324 124 11 10 2592 241 121 12 11 2624 166 121 17 13 2656 89 120 19 12 2700 -24 119 22 16
horse chestnut 6 2555 362 117 13 10 2592 267 119 10 10 2624 193 120 11 9 2657 130 119 11 9 2714 -24 117 12 10
skin skin 2 3570 197 170 4 4 3574 196 170 4 4 3580 193 166 4 4
END market.txt */
