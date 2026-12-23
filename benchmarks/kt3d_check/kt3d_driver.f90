! Driver for the GSLIB kt3d routine distributed with PyGSLIB (commit c26c3bf). Reads one case, writes estimate and variance.
program drv
  use commons
  implicit none
  integer nd,nout,ndmax,ndmin,ktype,nst,i,na,neq,c0i,c1i,cr
  real, allocatable :: d(:,:),q(:,:),est(:),kv(:),lag(:),wm(:),id2(:),nn(:),cdf(:,:),dd(:,:),dw(:),dk(:),km(:,:)
  integer, allocatable :: it(:),bh(:)
  real, allocatable :: v(:,:),z0(:),zq(:)
  integer idr(9),ng
  real s(6),skm,c0,b(3),sz(3),cut(1),g(3)
  real*8 cbb
  character(len=250) er,wa
  character(len=200) fi,fo
  call get_command_argument(1,fi); call get_command_argument(2,fo)
  open(1,file=fi); read(1,*) nd,nout,nst,ndmax,ndmin,ktype; read(1,*) skm,c0; read(1,*) s; read(1,*) b; read(1,*) sz; read(1,*) ng
  allocate(it(nst),v(7,nst),d(4,nd),q(3,nout),bh(nd),z0(nd),zq(nout),est(nout),kv(nout),lag(nout),wm(nout),id2(nout),nn(nout),cdf(nout,1))
  allocate(dd(ndmax,4),dw(ndmax+11),dk(ndmax+11),km(ndmax+11,ndmax+11))
  do i=1,nst; read(1,*) it(i),v(:,i); end do
  do i=1,nd; read(1,*) d(:,i); end do
  do i=1,nout; read(1,*) q(:,i); end do
  close(1); bh=1; z0=0; zq=0; idr=0; cut=0; call set_unest(-999.0)
  call system_clock(c0i,cr)
  call pykt3d(nd,d(1,:),d(2,:),d(3,:),d(4,:),z0,bh,ng,ng,ng,b(1),b(2),b(3),sz(1),sz(2),sz(3),1,1,1, &
    s(1),s(2),s(3),ndmax,ndmin,0,0,s(4),s(5),s(6),idr,0,ktype,skm,0,0,1,cut, &
    nst,c0,it,v(1,:),v(2,:),v(3,:),v(4,:),v(5,:),v(6,:),v(7,:),nout,q(1,:),q(2,:),q(3,:),zq,est,kv,cdf, &
    0,cbb,neq,na,dd(:,1),dd(:,2),dd(:,3),dd(:,4),dw,g(1),g(2),g(3),dk,km,er,wa,2.0,id2,nn,lag,wm)
  call system_clock(c1i)
  open(2,file=fo); write(2,*) real(c1i-c0i)/cr; do i=1,nout; write(2,'(2es25.16)') est(i),kv(i); end do; close(2)
end program
