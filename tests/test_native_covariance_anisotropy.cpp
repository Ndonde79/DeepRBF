#include "deeprbf/gc_geostatistics.hpp"
#include "deeprbf/gc_simulation.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <limits>
using namespace deeprbf;
static void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
static bool close(double a,double b,double tol=1e-12){return std::abs(a-b)<=tol;}
int main(){
 check(close(spherical_covariance(0,2,0.2),2),"covariance origin");
 check(close(spherical_covariance(0.5,2,0.2),1.8*(1-0.75+0.0625)),"covariance interior");
 check(close(spherical_covariance(1,2,0.2),0),"covariance range");
 check(close(spherical_covariance(2,2,0.2),0),"covariance outside range");
 Point3 o{0,0,0},x{10,0,0},y{0,10,0},z{0,0,10};
 // 4.0.1: GSLIB frame (azimuth of the major axis clockwise from north), as kriging_gslib and the docs.
 check(close(anisotropic_scaled_distance(o,y,20,10,5,0,0,0),0.5),"major axis north at azimuth 0");
 check(close(anisotropic_scaled_distance(o,x,20,10,5,0,0,0),1),"minor axis east at azimuth 0");
 check(close(anisotropic_scaled_distance(o,z,20,10,5,0,0,0),2),"vertical axis");
 check(close(anisotropic_scaled_distance(o,x,20,10,5,90,0,0),0.5),"major axis east at azimuth 90");
 check(close(anisotropic_scaled_distance(o,y,20,10,5,90,0,0),1),"minor axis north at azimuth 90");
 // three principal axes of a dipping, raked ellipsoid against the GSLIB setrot matrix
 const auto R=gslib_rotation(30,20,10,80,20,5);
 for(int ax=0;ax<3;++ax){
   // world vector of principal axis ax = row ax of the rotation (rows are orthogonal up to the 1/range scale)
   double n=std::sqrt(R[3*ax]*R[3*ax]+R[3*ax+1]*R[3*ax+1]+R[3*ax+2]*R[3*ax+2]);
   Point3 d{R[3*ax]/n*10,R[3*ax+1]/n*10,R[3*ax+2]/n*10};
   const double expect=10.0/(ax==0?80.0:ax==1?20.0:5.0);
   check(close(anisotropic_scaled_distance(o,d,80,20,5,30,20,10),expect,1e-12),"principal axis of a rotated ellipsoid");
 }
 bool threw=false;try{(void)spherical_covariance(0.2,1,2);}catch(const std::invalid_argument&){threw=true;}
 check(threw,"invalid covariance parameters not rejected");
 std::cout<<"covariance and anisotropy: 13 checks passed\n";
}
