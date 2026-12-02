subroutine b4step2(mbc,mx,my,meqn,q,xlower,ylower,dx,dy,t,dt,maux,aux)

!! If srcintegrator == 'sts', apply the
!! predictor of the split trapezoidal source step (nlsh_sts.f90) to every
!! cell of the patch, ghost cells included.  The corrector is applied in
!! src2.  For any other srcintegrator this routine does nothing.

    use cparam_mod, only: srcintegrator
    use nlsh_sts_module, only: nlsh_sts_predictor
    implicit none
    integer, intent(in) :: mbc,mx,my,meqn,maux
    real(kind=8), intent(in) :: xlower,ylower,dx,dy,t,dt
    real(kind=8), intent(inout) :: q(meqn,1-mbc:mx+mbc,1-mbc:my+mbc)
    real(kind=8), intent(inout) :: aux(maux,1-mbc:mx+mbc,1-mbc:my+mbc)

    if (trim(srcintegrator) == 'sts') call nlsh_sts_predictor(mbc,mx,my,meqn,q,dt)

end subroutine b4step2
